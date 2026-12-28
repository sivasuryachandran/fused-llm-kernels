"""Second follow-up (F1-F4): four checks the first follow-up run left open. Predictions committed first in
results/followup2_predictions.md. No kernel code is involved: these call the existing kernels and PyTorch.

    python bench/followup2.py --f1 --f2 --f3 --f4      # any subset; logs go to the terminal

F1  G4 again without Nsight's per-kernel cache flush (PyTorch unfused vs fused add + RMSNorm, 4,096 x 2,048)
F2  SDPA with 4-D inputs: which backend runs, its time and error, next to our v2
F3  max abs error of torch.softmax (fp32, GPU) on long rows, next to our two kernels
F4  Nsight on long softmax rows: copies of the input read from DRAM, for online, 3-pass and torch.softmax
Exit code 0 = every correctness check passed, 1 = one failed. F2 and F3 report errors against float64.
"""
import argparse
import csv
import io
import os
import subprocess
import sys
import warnings

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import bench as B  # noqa: E402
import fused_kernels as fk  # noqa: E402
import ncu_bytes  # noqa: E402
from gaps import (ATTN_TOL, ATTN_TOL_N4096, SOFTMAX_TOL, cuda_kernels, gpu_name_line, per_kernel_table, qkv,  # noqa: E402
                  write_csv, write_md)
from reference import attention_ref_per_head  # noqa: E402

PY = os.environ.get("PYTHON", sys.executable)


# ------------------------------------------------------------------------------------------ F1
def ncu_csv(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True)
    lines = [l for l in out.stdout.splitlines() if l.startswith('"')]
    if not lines:
        raise RuntimeError(out.stdout[-2000:] + out.stderr[-2000:])
    kernels = {}
    for r in csv.DictReader(io.StringIO("\n".join(lines))):
        k = kernels.setdefault(r["ID"], {"name": r["Kernel Name"]})
        k[r["Metric Name"]] = float(r["Metric Value"].replace(",", "")) * ncu_bytes.SCALE.get(
            r["Metric Unit"].strip().lower(), 1)
    return list(kernels.values())


def f1():
    metrics = ["dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_sectors_srcunit_tex_op_read.sum",
               "gpu__time_duration.sum"]
    rows = []
    for op in ("torch", "fused"):
        for cache in ("none", "all"):
            cmd = ["ncu", "--csv", "--clock-control", "none", "--cache-control", cache, "--replay-mode", "application",
                   "--profile-from-start", "off", "--metrics", ",".join(metrics),
                   PY, os.path.join(HERE, "ncu_cold_target.py"), "--op", op]
            ks = ncu_csv(cmd)
            s = lambda m: sum(k.get(m, 0) for k in ks)
            row = dict(op="torch_unfused" if op == "torch" else "ours_fused", size="4096x2048", ncu_cache_control=cache,
                       n_kernels=len(ks), dram_read_MB=round(s("dram__bytes_read.sum") / 1e6, 1),
                       dram_write_MB=round(s("dram__bytes_write.sum") / 1e6, 1),
                       l2_read_requests_MB=round(32 * s("lts__t_sectors_srcunit_tex_op_read.sum") / 1e6, 1),
                       time_us=round(s("gpu__time_duration.sum"), 1),
                       per_kernel_dram_read_MB=" | ".join(f"{k['dram__bytes_read.sum'] / 1e6:.1f}" for k in ks),
                       kernel_names=" | ".join(k["name"][:40] for k in ks))
            rows.append(row)
            print(row)
    write_csv("results/f1_ncu_no_flush.csv", rows)
    md = ["# F1: PyTorch's unfused add + RMSNorm without Nsight's per-kernel cache flush", "", gpu_name_line(), "",
          "Whole op profiled once, starting cold (256 MB write flush in the same process just before it). "
          "`none` keeps L2 contents between the op's kernels; `all` (Nsight's default, what G4 used) flushes L2 "
          "before every kernel. x and r are 33.5 MB each, so reading them once is 67.1 MB.", "",
          "| Op | Nsight cache control | Kernels | DRAM read (MB) | DRAM write (MB) | L2 read requests (MB) | "
          "Kernel time sum (µs) | DRAM read per kernel (MB) |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    md += [f"| {r['op']} | {r['ncu_cache_control']} | {r['n_kernels']} | {r['dram_read_MB']} | {r['dram_write_MB']} | "
           f"{r['l2_read_requests_MB']} | {r['time_us']} | {r['per_kernel_dram_read_MB']} |" for r in rows]
    write_md("results/f1_ncu_no_flush.md", md)
    return True  # bytes only; correctness of both ops at this shape was checked in G4 and G6


# ------------------------------------------------------------------------------------------ F2
def sdpa_call(q, k, v):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.cuda.synchronize()
    return out, [str(x.message).splitlines()[0][:150] for x in w]


def f2():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    ok, rows = True, []
    md = ["# F2: SDPA with 4-D inputs `[1, BH, N, D]` (fp32, causal)", "", gpu_name_line(), "",
          "G2 called SDPA with 3-D `[BH, N, D]` tensors, as `bench.py` does. Same data here, viewed as 4-D.", "",
          "| Model | Shape | Input | Kernels launched | SDPA (ms) | Our v2 (ms) | v2 ÷ SDPA time | SDPA max abs err | "
          "Warnings |", "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for model, cfg in B.MODELS.items():
        BH, D = cfg["heads"], cfg["head_dim"]
        for N in (128, 512, 1024, 2048, 4096):
            q, k, v = qkv(BH, N, D)
            ref = attention_ref_per_head(q, k, v, True)
            bound = ATTN_TOL_N4096 if N > 2048 else ATTN_TOL
            t_v2 = B.time_ms(lambda: fk.attention_version(q, k, v, True, 2))
            for shape in ("3-D", "4-D"):
                qq, kk, vv = (t if shape == "3-D" else t.view(1, BH, N, D) for t in (q, k, v))
                out, warns = sdpa_call(qq, kk, vv)
                err = (out.reshape(BH, N, D).double() - ref).abs().max().item()
                ok &= err <= bound
                tab = per_kernel_table(cuda_kernels(lambda: F.scaled_dot_product_attention(qq, kk, vv, is_causal=True)), 1)
                t = B.time_ms(lambda: F.scaled_dot_product_attention(qq, kk, vv, is_causal=True))
                names = "<br>".join(f"`{n[:90]}` × {c:g}" for n, (c, _) in tab.items())
                row = dict(model=model, BH=BH, N=N, D=D, input=shape, n_kernels=sum(c for c, _ in tab.values()),
                           sdpa_ms=float(t), v2_ms=float(t_v2), v2_over_sdpa=float(t_v2) / float(t), sdpa_err=err,
                           bound=bound, correct=err <= bound, warnings=" / ".join(sorted(set(warns)))[:300],
                           kernels=" | ".join(n[:90] for n in tab))
                rows.append(row)
                print({k_: v_ for k_, v_ in row.items() if k_ != "kernels"})
                md.append(f"| {model} | BH{BH} N{N} D{D} | {shape} | {names} | {float(t):.3f} | {float(t_v2):.3f} | "
                          f"{float(t_v2) / float(t):.2f} | {err:.2e} | {row['warnings'][:120] or 'none'} |")
            del q, k, v, ref
    md += ["", "## Each backend forced on its own, TinyLlama BH 32, N 2,048, causal", "",
           "| Backend | 3-D input | 4-D input |", "| --- | --- | --- |"]
    q, k, v = qkv(32, 2048, 64)
    ref = attention_ref_per_head(q, k, v, True)
    for name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"):
        be = getattr(SDPBackend, name, None)
        cells = []
        for shape in ("3-D", "4-D"):
            qq, kk, vv = (t if shape == "3-D" else t.view(1, 32, 2048, 64) for t in (q, k, v))
            if be is None:
                cells.append("not in this version")
                continue
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter("always")
                try:
                    with sdpa_kernel(be):
                        out = F.scaled_dot_product_attention(qq, kk, vv, is_causal=True)
                        torch.cuda.synchronize()
                    err = (out.reshape(32, 2048, 64).double() - ref).abs().max().item()
                    ok &= err <= ATTN_TOL
                    cells.append(f"runs, max abs err {err:.2e}")
                except RuntimeError:
                    # PyTorch gives its reasons as warnings just before raising "No available kernel"
                    why = "; ".join(sorted({str(w.message).splitlines()[0][:100] for w in wl}))
                    cells.append(f"refuses ({why or 'no reason given'})")
        md.append(f"| {name} | {cells[0]} | {cells[1]} |")
    write_csv("results/f2_sdpa_4d.csv", rows)
    write_md("results/f2_sdpa_4d.md", md)
    return ok


# ------------------------------------------------------------------------------------------ F3
def f3():
    torch.manual_seed(0)
    p = torch.cuda.get_device_properties(0)
    slots = p.multi_processor_count * (p.max_threads_per_multi_processor // 256)
    rows, ok = [], True
    for cols in (32768, 65536, 98304, 262144):
        nrows = max(1, round((512 << 20) / (slots * cols * 4))) * slots  # same row counts as the G1 sweep
        x = 3 * torch.randn(nrows, cols, device="cuda")
        ref = torch.softmax(x.double(), -1)
        r = dict(cols=cols, rows=nrows, max_p=ref.max().item())
        for impl, fn in (("ours_online", fk.softmax), ("ours_3pass", fk.softmax3), ("torch_fp32", lambda t: torch.softmax(t, -1))):
            d = (fn(x).double() - ref).abs()
            big = ref > 1e-3
            r[f"{impl}_max_abs_err"] = d.max().item()
            r[f"{impl}_max_rel_err_p_gt_1e-3"] = (d[big] / ref[big]).max().item()
        r["ours_online_over_torch"] = r["ours_online_max_abs_err"] / r["torch_fp32_max_abs_err"]
        rows.append(r)
        print(r)
        del x, ref
    write_csv("results/f3_softmax_longrow_error.csv", rows)
    return ok  # a diagnostic: the 1e-6 bound is reported, not enforced, here


# ------------------------------------------------------------------------------------------ F4
def f4():
    extra = ["lts__t_sector_hit_rate.pct", "dram__throughput.avg.pct_of_peak_sustained_elapsed"]
    p = torch.cuda.get_device_properties(0)
    slots = p.multi_processor_count * (p.max_threads_per_multi_processor // 256)
    rows = []
    for cols in (4096, 16384, 32768, 65536, 262144):
        nrows = max(1, round((512 << 20) / (slots * cols * 4))) * slots
        n = nrows * cols * 4
        for impl, kernel, regex in (("ours_online", "softmax", "regex:online_softmax_kernel"),
                                    ("ours_3pass", "softmax3", "regex:softmax3_kernel"),
                                    ("torch_softmax", "torch_softmax", None)):
            ks = ncu_bytes.run(f"--kernel {kernel} --rows {nrows} --H {cols}", regex, ncu_bytes.METRICS + extra)
            s = lambda m: sum(k.get(m, 0) for k in ks)
            r = dict(impl=impl, cols=cols, rows=nrows, n_kernels=len(ks), input_MB=round(n / 1e6, 1),
                     input_copies_read=round(s("dram__bytes_read.sum") / n, 3),
                     output_copies_written=round(s("dram__bytes_write.sum") / n, 3),
                     l2_hit_rate_pct=round(max(k.get("lts__t_sector_hit_rate.pct", 0) for k in ks), 1),
                     dram_throughput_pct=round(max(k.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", 0) for k in ks), 1),
                     achieved_occupancy_pct=round(max(k.get("sm__warps_active.avg.pct_of_peak_sustained_active", 0) for k in ks), 1),
                     ncu_time_us=round(s("gpu__time_duration.sum"), 1), kernel_names=" | ".join(k["name"][:60] for k in ks))
            rows.append(r)
            print(r)
    write_csv("results/f4_ncu_softmax_rowlen.csv", rows)
    return True


if __name__ == "__main__":
    os.chdir(ROOT)
    ap = argparse.ArgumentParser()
    for f in ("f1", "f2", "f3", "f4"):
        ap.add_argument(f"--{f}", action="store_true")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    good = True
    for f in ("f1", "f2", "f3", "f4"):
        if getattr(a, f):
            print(f"===== {f}")
            res = globals()[f]()
            print(f"===== {f}: {'PASS' if res else 'FAIL'}")
            good &= res
    sys.exit(0 if good else 1)
