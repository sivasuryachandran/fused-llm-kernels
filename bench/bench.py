"""Latency, achieved bandwidth and TFLOP/s for every kernel and baseline. Writes results/bench.csv.

    python bench/bench.py                       # all kernels, Qwen2.5-0.5B + TinyLlama shapes
    python bench/bench.py --only attention --peak-gbps 300
    python bench/bench.py --cold                # every timing with a cold L2: writes results/bench_cold.csv
    python bench/bench.py --cold-vs-warm        # warm vs cold table: results/cold_vs_warm.{csv,md}
    python bench/bench.py --softmax-rowlen      # online vs 3-pass softmax, 2K to 256K columns: results/softmax_rowlen.{csv,md}

Byte counts are the minimum DRAM traffic each implementation needs (model-based). Cross-check them with
Nsight Compute's dram__bytes (scripts/ncu_all.sh); for the PyTorch baselines count the kernels it actually
launches in Nsight Systems rather than trusting the model.
"""
import argparse
import csv
import os
import platform
import statistics
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

import fused_kernels as fk

# Peak DRAM bandwidth (GB/s) and fp32 non-tensor-core peak (TFLOP/s) from NVIDIA spec sheets.
GPU_SPECS = {
    "T4": (320, 8.1),
    "L4": (300, 30.3),
    "A10": (600, 31.2),
    "A100-SXM4-40GB": (1555, 19.5),
    "A100-PCIE-40GB": (1555, 19.5),
    "A100-SXM4-80GB": (2039, 19.5),
    "A100 80GB PCIe": (1935, 19.5),
    "H100 PCIe": (2000, 51.2),
    "H100 80GB HBM3": (3350, 66.9),
    "RTX 4090": (1008, 82.6),
    "RTX 3090": (936, 35.6),
}

MODELS = {"qwen2.5-0.5b": dict(hidden=896, heads=14, head_dim=64), "tinyllama-1.1b": dict(hidden=2048, heads=32, head_dim=64)}


def gpu_specs(name):
    # Longest key first, so "NVIDIA A100-SXM4-40GB" matches "A100-SXM4-40GB" and not "A10", and "L40S" isn't read as "L4".
    for key in sorted(GPU_SPECS, key=len, reverse=True):
        if key.lower() in name.lower():
            return GPU_SPECS[key]
    return None, None


# ---------------------------------------------------------------- cold L2
# Warm timing reruns a kernel on the same buffers, so anything smaller than L2 (72 MB on an RTX 4090) is served
# from cache, not DRAM. Cold timing touches a 256 MB junk buffer before every timed run to push our data out.
#   write: flush.zero_()      the flush asked for; leaves L2 full of dirty lines that must be written back to
#                             DRAM while our kernel runs, which can add time that isn't our kernel's own traffic
#   read:  flush.sum()        leaves only clean lines; nothing to write back. Used as a cross-check
FLUSH_MODE = None  # None = warm (default, unchanged); "write" / "read" = cold
_flush_buf = None


def l2_flush(mode):
    global _flush_buf
    if _flush_buf is None:
        _flush_buf = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    if mode == "write":
        _flush_buf.zero_()
    else:
        _flush_buf.sum(dtype=torch.int32)


class Timing(float):
    """A median time in ms that also carries the spread of the runs it came from (G3).

    It *is* a float equal to the median, so every existing caller that does arithmetic with time_ms() gets exactly
    the same number as before. Recorder.add reads .stats when it is there and adds min/max/IQR/std columns.
    """

    def __new__(cls, times):
        t = sorted(times)
        obj = super().__new__(cls, statistics.median(t))  # same median as before this class existed
        q1, q3 = float(np.percentile(t, 25)), float(np.percentile(t, 75))
        obj.stats = dict(ms_min=t[0], ms_max=t[-1], ms_q1=q1, ms_q3=q3, ms_iqr=q3 - q1,
                         ms_std=statistics.stdev(t) if len(t) > 1 else 0.0, n_reps=len(t))
        return obj


def time_ms(fn, warmup=10, reps=100, flush="default"):
    flush = FLUSH_MODE if flush == "default" else flush
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        if flush:
            l2_flush(flush)  # queued on the same stream before s: finishes before s is timestamped, never counted
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return Timing(times)  # behaves as the median (a float); .stats holds min/max/IQR/std


def time_cpu_ms(fn, reps=3):
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1e3)
    return statistics.median(times)


def measure_copy_gbps(n_bytes=1 << 30):
    """Achievable DRAM bandwidth: a 1 GiB device-to-device copy reads and writes every byte once."""
    a = torch.empty(n_bytes // 4, device="cuda")
    b = torch.empty_like(a)
    ms = time_ms(lambda: b.copy_(a), warmup=3, reps=20)
    del a, b
    return 2 * n_bytes / (ms * 1e-3) / 1e9


def gbps(nbytes, ms):
    return nbytes / (ms * 1e-3) / 1e9


class Recorder:
    FIELDS = ["kernel", "impl", "model", "shape", "ms", "bytes", "gbps", "pct_peak_bw", "pct_measured_bw", "flops", "tflops",
              "max_err_vs_fp64", "speedup_vs_eager", "speedup_vs_unfused",
              # spread of the timed runs behind the median "ms" (G3); empty for CPU timings
              "ms_min", "ms_max", "ms_q1", "ms_q3", "ms_iqr", "ms_std", "n_reps"]

    def __init__(self, peak_gbps, measured_gbps=None):
        # peak: spec-sheet DRAM bandwidth. measured: what a large device-to-device copy actually reaches on this
        # card. Both are reported so "% of peak" can't be read as flattering or unflattering by choice of denominator.
        self.rows, self.peak, self.measured = [], peak_gbps, measured_gbps

    def add(self, kernel, impl, model, shape, ms, nbytes=None, flops=None, err=None):
        r = dict(kernel=kernel, impl=impl, model=model, shape=shape, ms=round(ms, 5))
        for k, v in getattr(ms, "stats", {}).items():
            r[k] = v if k == "n_reps" else round(v, 5)
        if nbytes:
            r["bytes"] = int(nbytes)
            r["gbps"] = round(gbps(nbytes, ms), 1)
            if self.peak:
                r["pct_peak_bw"] = round(100 * gbps(nbytes, ms) / self.peak, 1)
            if self.measured:
                r["pct_measured_bw"] = round(100 * gbps(nbytes, ms) / self.measured, 1)
        if flops:
            r["flops"] = int(flops)
            r["tflops"] = round(flops / (ms * 1e-3) / 1e12, 3)
        if err is not None:
            r["max_err_vs_fp64"] = f"{err:.2e}"
        self.rows.append(r)
        print(f"{kernel:12s} {impl:22s} {model:15s} {shape:24s} {ms:9.4f} ms "
              f"{r.get('gbps', ''):>8} GB/s {r.get('pct_peak_bw', ''):>6}% {r.get('tflops', ''):>8} TFLOP/s")
        return r

    def speedups(self):
        groups = {}
        for r in self.rows:
            groups.setdefault((r["kernel"], r["model"], r["shape"]), []).append(r)
        for rows in groups.values():
            ref = {r["impl"]: r["ms"] for r in rows}
            eager = ref.get("torch_eager") or ref.get("torch_sdpa")
            unfused = ref.get("unfused_cublas")
            for r in rows:
                if r["impl"].startswith("ours"):
                    if eager:
                        r["speedup_vs_eager"] = round(eager / r["ms"], 2)
                    if unfused:
                        r["speedup_vs_unfused"] = round(unfused / r["ms"], 2)

    def write(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            w.writeheader()
            w.writerows(self.rows)
        print(f"wrote {path}")


def max_err(out, ref):
    return (out.double() - ref).abs().max().item()


# ---------------------------------------------------------------- RMSNorm
def bench_rmsnorm(rec, model, H, rows_list, eps=1e-6, cpu=True):
    for rows in rows_list:
        shape = f"{rows}x{H}"
        x = torch.randn(rows, H, device="cuda")
        r0 = torch.randn(rows, H, device="cuda")
        w = torch.rand(H, device="cuda") + 0.5
        h64 = x.double() + r0.double()
        ref = h64 * torch.rsqrt(h64.pow(2).mean(-1, keepdim=True) + eps) * w.double()
        n = rows * H * 4

        r = r0.clone()
        ms = time_ms(lambda: fk.add_rmsnorm(x, r, w, eps))  # r drifts across reps; timing only
        r = r0.clone()
        err = max_err(fk.add_rmsnorm(x, r, w, eps), ref)
        rec.add("add_rmsnorm", "ours_fused", model, shape, ms, nbytes=4 * n + H * 4, err=err)

        def eager():
            h = x + r0
            return F.rms_norm(h, (H,), w, eps) if hasattr(F, "rms_norm") else h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * w

        ms = time_ms(eager)
        # add: read x, r, write h (3n); norm: read h (+1 for the reduction pass if not fused), write y
        rec.add("add_rmsnorm", "torch_eager", model, shape, ms, nbytes=6 * n, err=max_err(eager(), ref))

        if cpu:
            xn, rn, wn = x.cpu().numpy(), r0.cpu().numpy(), w.cpu().numpy()

            def np_ref():
                h = xn + rn
                return h / np.sqrt((h * h).mean(-1, keepdims=True) + eps) * wn

            ms = time_cpu_ms(np_ref)
            rec.add("add_rmsnorm", "cpu_numpy", model, shape, ms, nbytes=4 * n)


# ---------------------------------------------------------------- softmax
def bench_softmax(rec, model, shapes, cpu=True):
    for rows, cols in shapes:
        shape = f"{rows}x{cols}"
        x = 3 * torch.randn(rows, cols, device="cuda")
        ref = torch.softmax(x.double(), -1)
        n = rows * cols * 4
        rec.add("softmax", "ours_online", model, shape, time_ms(lambda: fk.softmax(x)), nbytes=2 * n,
                err=max_err(fk.softmax(x), ref))
        rec.add("softmax", "ours_3pass", model, shape, time_ms(lambda: fk.softmax3(x)), nbytes=2 * n,
                err=max_err(fk.softmax3(x), ref))
        rec.add("softmax", "torch_eager", model, shape, time_ms(lambda: torch.softmax(x, -1)), nbytes=2 * n,
                err=max_err(torch.softmax(x, -1), ref))
        if cpu:
            xn = x.cpu().numpy()

            def np_ref():
                e = np.exp(xn - xn.max(-1, keepdims=True))
                return e / e.sum(-1, keepdims=True)

            rec.add("softmax", "cpu_numpy", model, shape, time_cpu_ms(np_ref), nbytes=2 * n)


# ---------------------------------------------------------------- attention
def attention_flops(BH, N, D, causal):
    f = 4 * BH * N * N * D  # QK^T and PV, 2 flops per MAC
    return f / 2 if causal else f


def bench_attention(rec, model, BH, D, Ns, causal=True, cpu_max_n=1024, check_max_n=2048):
    for N in Ns:
        shape = f"BH{BH} N{N} D{D}{' causal' if causal else ''}"
        q, k, v = (torch.randn(BH, N, D, device="cuda") for _ in range(3))
        flops = attention_flops(BH, N, D, causal)
        io_bytes = 4 * BH * N * D * 4  # read q, k, v once + write o: the fused lower bound
        ref = None
        if N <= check_max_n:
            s = (q.double() @ k.double().transpose(-1, -2)) / D ** 0.5
            if causal:
                s = s.masked_fill(torch.ones(N, N, dtype=torch.bool, device="cuda").triu(1), float("-inf"))
            ref = torch.softmax(s, -1) @ v.double()
            del s

        for ver in (1, 2, 3):
            fn = lambda ver=ver: fk.attention_version(q, k, v, causal, ver)
            err = max_err(fn(), ref) if ref is not None else None
            rec.add("attention", f"ours_v{ver}", model, shape, time_ms(fn, reps=30), nbytes=io_bytes, flops=flops, err=err)

        sdpa = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        rec.add("attention", "torch_sdpa", model, shape, time_ms(sdpa, reps=30), nbytes=io_bytes, flops=flops,
                err=max_err(sdpa(), ref) if ref is not None else None)

        mask = torch.ones(N, N, dtype=torch.bool, device="cuda").triu(1) if causal else None

        def unfused():  # explicit matmuls on cuBLAS, materializes the N x N score matrix
            s = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / D ** 0.5)
            if mask is not None:
                s = s.masked_fill(mask, float("-inf"))
            return torch.matmul(torch.softmax(s, -1), v)

        # q,k,v,o + scores written, read for softmax, probs written, read for PV
        unfused_bytes = io_bytes + 4 * BH * N * N * 4
        rec.add("attention", "unfused_cublas", model, shape, time_ms(unfused, reps=30), nbytes=unfused_bytes,
                flops=flops, err=max_err(unfused(), ref) if ref is not None else None)

        if N <= cpu_max_n:
            qn, kn, vn = (a.cpu().numpy() for a in (q, k, v))
            cmask = np.triu(np.ones((N, N), bool), 1) if causal else None

            def np_ref():
                s = qn @ kn.transpose(0, 2, 1) / np.sqrt(D)
                if cmask is not None:
                    s = np.where(cmask, -np.inf, s)
                e = np.exp(s - s.max(-1, keepdims=True))
                return (e / e.sum(-1, keepdims=True)) @ vn

            rec.add("attention", "cpu_numpy", model, shape, time_cpu_ms(np_ref, reps=1), nbytes=io_bytes, flops=flops)
        del q, k, v
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- warm vs cold
def flush_check(H=2048, rows=1024, min_ratio=1.2):
    """Does the flush work? A 1K-token add+RMSNorm (32 MB of traffic) fits in L2, so cold must be clearly slower."""
    x, r, w = torch.randn(rows, H, device="cuda"), torch.randn(rows, H, device="cuda"), torch.rand(H, device="cuda")
    fn = lambda: fk.add_rmsnorm(x, r, w, 1e-6)
    t = {m: time_ms(fn, flush=m) for m in (None, "write", "read")}
    print(f"flush check, add_rmsnorm {rows}x{H}: warm {t[None] * 1e3:.1f} us | cold (write flush) {t['write'] * 1e3:.1f} us"
          f" | cold (read flush) {t['read'] * 1e3:.1f} us")
    # The gate is the specified write flush. The read flush is reported as a cross-check only.
    ok = t["write"] / t[None] >= min_ratio
    print("flush check:", "PASS" if ok else f"FAIL: cold is less than {min_ratio}x warm, so the flush isn't evicting our data",
          f"(write flush {t['write'] / t[None]:.2f}x warm; read flush {t['read'] / t[None]:.2f}x warm, cross-check only)")
    return ok, t


def cold_vs_warm(peak_gbps, out_csv, H=2048, tokens=(1024, 2048, 4096, 8192, 16384)):
    cases = []  # (kernel, size, ours_name, ours_fn, base_name, base_fn, model_bytes_ours, reps)
    for n in tokens:
        x, r0, w = torch.randn(n, H, device="cuda"), torch.randn(n, H, device="cuda"), torch.rand(H, device="cuda") + 0.5
        r = r0.clone()
        cases.append(("add_rmsnorm", f"{n}x{H}", "ours_fused", lambda x=x, r=r, w=w: fk.add_rmsnorm(x, r, w, 1e-6),
                      "torch_unfused", lambda x=x, r0=r0, w=w: F.rms_norm(x + r0, (H,), w, 1e-6), 4 * n * H * 4 + H * 4, 100))
    for n in tokens:
        x = 3 * torch.randn(n, H, device="cuda")
        cases.append(("softmax", f"{n}x{H}", "ours_online", lambda x=x: fk.softmax(x),
                      "torch_softmax", lambda x=x: torch.softmax(x, -1), 2 * n * H * 4, 100))
    for model, cfg in MODELS.items():
        BH, D = cfg["heads"], cfg["head_dim"]
        for N in (128, 512, 1024, 2048, 4096):
            q, k, v = (torch.randn(BH, N, D, device="cuda") for _ in range(3))
            cases.append(("attention", f"{model} BH{BH} N{N} D{D} causal", "ours_v2",
                          lambda q=q, k=k, v=v: fk.attention_version(q, k, v, True, 2), "torch_sdpa",
                          lambda q=q, k=k, v=v: F.scaled_dot_product_attention(q, k, v, is_causal=True),
                          4 * BH * N * D * 4, 30))
    rows = []
    for kernel, size, on, ofn, bn, bfn, nbytes, reps in cases:
        t = {(who, m): time_ms(fn, reps=reps, flush=m) for who, fn in (("ours", ofn), ("base", bfn))
             for m in (None, "write", "read")}
        row = dict(kernel=kernel, size=size, ours=on, baseline=bn, bytes_ours=nbytes,
                   ours_warm_ms=t["ours", None], base_warm_ms=t["base", None],
                   ours_cold_ms=t["ours", "write"], base_cold_ms=t["base", "write"],
                   warm_speedup=t["base", None] / t["ours", None], cold_speedup=t["base", "write"] / t["ours", "write"],
                   ours_gbps_warm=gbps(nbytes, t["ours", None]), ours_gbps_cold=gbps(nbytes, t["ours", "write"]),
                   ours_cold_readflush_ms=t["ours", "read"], base_cold_readflush_ms=t["base", "read"],
                   cold_speedup_readflush=t["base", "read"] / t["ours", "read"],
                   ours_gbps_cold_readflush=gbps(nbytes, t["ours", "read"]))
        if peak_gbps:
            row["ours_pct_peak_cold"] = 100 * row["ours_gbps_cold"] / peak_gbps
        rows.append(row)
        print(f"{kernel:11s} {size:36s} warm {row['ours_warm_ms']:.4f}/{row['base_warm_ms']:.4f} ms "
              f"cold {row['ours_cold_ms']:.4f}/{row['base_cold_ms']:.4f} ms  speedup {row['warm_speedup']:.2f} -> "
              f"{row['cold_speedup']:.2f} (read flush {row['cold_speedup_readflush']:.2f})  {row['ours_gbps_cold']:.0f} GB/s cold")
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    fields = list(rows[0].keys()) + (["ours_pct_peak_cold"] if "ours_pct_peak_cold" not in rows[0] else [])
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(fields)))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
    us = lambda ms: f"{ms * 1e3:.1f}"
    md = ["| Kernel | Size | Warm time ours / PyTorch (µs) | Cold time ours / PyTorch (µs) | Warm speedup | "
          "Cold speedup | GB/s cold (ours) |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        md.append(f"| {r['kernel']} ({r['ours']} vs {r['baseline']}) | {r['size']} | {us(r['ours_warm_ms'])} / "
                  f"{us(r['base_warm_ms'])} | {us(r['ours_cold_ms'])} / {us(r['base_cold_ms'])} | "
                  f"{r['warm_speedup']:.2f}× | {r['cold_speedup']:.2f}× | {r['ours_gbps_cold']:.0f} |")
    out_md = os.path.splitext(out_csv)[0] + ".md"
    open(out_md, "w").write("\n".join(md) + "\n")
    print(f"wrote {out_csv} and {out_md}")


# ---------------------------------------------------------------- softmax row-length sweep
# Online softmax reads each row twice, the 3-pass version three times; both write it once. Up to 4,096 columns they
# tied, because a 16 KB row is still cached when it is read again. This sweep finds the row length where that stops
# being true. The prediction was written down and committed before this ran: results/softmax_rowlen_prediction.md.
ROWLEN_COLS = (2048, 4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 262144)


def resident_rows():
    """Rows (blocks) the GPU runs at once: SMs x blocks per SM. Both softmax kernels fit 6 x 256-thread blocks per
    SM on an RTX 4090 (results/occupancy_theoretical.csv), limited by threads, so this is 128 x 6 = 768 there."""
    p = torch.cuda.get_device_properties(0)
    return p.multi_processor_count * (p.max_threads_per_multi_processor // 256)


def softmax_rowlen(peak_gbps, copy_gbps, out_csv, cols_list=ROWLEN_COLS, target_bytes=512 << 20, reps=50):
    """Online vs 3-pass softmax as rows get longer, total input held near 512 MB so it never fits in the 72 MB L2.

    The row count is a whole multiple of the rows the GPU runs at once, so every size runs in full waves: a partly
    filled last wave would slow long-row sizes for a reason that has nothing to do with caching.
    """
    slots = resident_rows()
    rows_out = []
    for cols in cols_list:
        waves = max(1, round(target_bytes / (slots * cols * 4)))
        rows = waves * slots
        x = 3 * torch.randn(rows, cols, device="cuda")
        ref = torch.softmax(x.double(), -1)
        err_online, err_3pass = max_err(fk.softmax(x), ref), max_err(fk.softmax3(x), ref)
        del ref
        n = rows * cols * 4  # one copy of the input, in bytes
        fns = {"online": lambda: fk.softmax(x), "3pass": lambda: fk.softmax3(x), "torch": lambda: torch.softmax(x, -1)}
        t = {(k, m): time_ms(fn, warmup=5, reps=reps, flush=m) for k, fn in fns.items() for m in (None, "write")}
        r = dict(cols=cols, rows=rows, row_kb=cols * 4 / 1024, input_mb=n / 1e6, waves=waves, resident_rows=slots)
        for mode, m in (("warm", None), ("cold", "write")):
            for k in fns:
                r[f"{k}_{mode}_ms"] = t[k, m]  # median
                st = t[k, m].stats
                r[f"{k}_{mode}_min_ms"], r[f"{k}_{mode}_max_ms"], r[f"{k}_{mode}_iqr_ms"] = st["ms_min"], st["ms_max"], st["ms_iqr"]
            r[f"ratio_3pass_over_online_{mode}"] = t["3pass", m] / t["online", m]
            # GB/s against the minimum traffic (read once + write once = 2n), the same convention as bench.csv.
            # A kernel whose extra reads go to DRAM shows up here as a lower number, not as more bytes.
            r[f"online_gbps_min_{mode}"] = gbps(2 * n, t["online", m])
            r[f"3pass_gbps_min_{mode}"] = gbps(2 * n, t["3pass", m])
        r["err_online"], r["err_3pass"] = err_online, err_3pass
        # A fast but wrong result is a failure: same 1e-6 bound as tests/test_softmax.py.
        r["correct"] = bool(err_online <= 1e-6 and err_3pass <= 1e-6)
        if peak_gbps:
            r["online_pct_peak_cold"] = 100 * r["online_gbps_min_cold"] / peak_gbps
            r["3pass_pct_peak_cold"] = 100 * r["3pass_gbps_min_cold"] / peak_gbps
        rows_out.append(r)
        print(f"softmax cols {cols:7d} rows {rows:6d} ({waves} waves): warm online {t['online', None] * 1e3:8.1f} us "
              f"3-pass {t['3pass', None] * 1e3:8.1f} us ratio {r['ratio_3pass_over_online_warm']:.3f} | cold ratio "
              f"{r['ratio_3pass_over_online_cold']:.3f} | err {err_online:.1e}/{err_3pass:.1e}")
        del x
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        for r in rows_out:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
    us = lambda ms: f"{ms * 1e3:,.1f}"
    md = [f"GPU: {torch.cuda.get_device_name()} | torch {torch.__version__} | copy bandwidth this run {copy_gbps:.0f} GB/s"
          f" | {slots} rows run at once | input held near {target_bytes >> 20} MiB per size",
          "",
          "| Columns | Row size | Rows | Online warm / cold (µs) | 3-pass warm / cold (µs) | PyTorch warm (µs) | "
          "3-pass ÷ online, warm | 3-pass ÷ online, cold | Online GB/s cold (min bytes) |",
          "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows_out:
        md.append(f"| {r['cols']:,} | {r['row_kb']:g} KB | {r['rows']:,} | {us(r['online_warm_ms'])} / {us(r['online_cold_ms'])} | "
                  f"{us(r['3pass_warm_ms'])} / {us(r['3pass_cold_ms'])} | {us(r['torch_warm_ms'])} | "
                  f"{r['ratio_3pass_over_online_warm']:.3f} | {r['ratio_3pass_over_online_cold']:.3f} | "
                  f"{r['online_gbps_min_cold']:.0f} |")
    out_md = os.path.splitext(out_csv)[0] + ".md"
    open(out_md, "w").write("\n".join(md) + "\n")
    print(f"wrote {out_csv} and {out_md}")
    return rows_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["rmsnorm", "softmax", "attention"])
    ap.add_argument("--peak-gbps", type=float, help="override spec-sheet peak DRAM bandwidth")
    ap.add_argument("--measured-gbps", type=float,
                    help="measured achievable bandwidth (e.g. from a large copy); adds a pct_measured_bw column")
    ap.add_argument("--no-cpu", action="store_true", help="skip NumPy CPU baselines")
    ap.add_argument("--out", default="results/bench.csv")
    ap.add_argument("--quick", action="store_true", help="fewer shapes, for a smoke test")
    ap.add_argument("--cold", action="store_true",
                    help="flush L2 (256 MB write) before every timed run; default output becomes results/bench_cold.csv")
    ap.add_argument("--cold-vs-warm", action="store_true",
                    help="only the warm vs cold comparison: results/cold_vs_warm.csv and .md")
    ap.add_argument("--softmax-rowlen", action="store_true",
                    help="only the online vs 3-pass softmax row-length sweep: results/softmax_rowlen.csv and .md")
    args = ap.parse_args()
    global FLUSH_MODE
    if args.cold and args.out == "results/bench.csv":
        args.out = "results/bench_cold.csv"  # never overwrite the warm results

    assert torch.cuda.is_available(), "needs a CUDA GPU"
    torch.backends.cuda.matmul.allow_tf32 = False  # fp32 everywhere, apples to apples
    torch.backends.cudnn.allow_tf32 = False
    name = torch.cuda.get_device_name()
    peak_bw, peak_tf = gpu_specs(name)
    peak_bw = args.peak_gbps or peak_bw
    print(f"GPU: {name} | peak BW {peak_bw} GB/s | fp32 peak {peak_tf} TFLOP/s | torch {torch.__version__} | "
          f"CUDA {torch.version.cuda} | {platform.processor() or platform.machine()}")
    if peak_bw is None:
        print("unknown GPU: pass --peak-gbps to get % of peak")

    if args.cold or args.cold_vs_warm or args.softmax_rowlen:
        ok, _ = flush_check()
        if not ok:
            raise SystemExit("stopping: the L2 flush didn't make a small kernel slower, so cold numbers would mean nothing")
    if args.cold_vs_warm:
        cold_vs_warm(peak_bw, "results/cold_vs_warm.csv")
        return
    if args.softmax_rowlen:
        copy_gbps = measure_copy_gbps()
        print(f"measured device-to-device copy bandwidth on this GPU: {copy_gbps:.0f} GB/s")
        softmax_rowlen(peak_bw, copy_gbps, "results/softmax_rowlen.csv")
        return
    if args.cold:
        FLUSH_MODE = "write"

    copy_gbps = measure_copy_gbps()
    print(f"measured device-to-device copy bandwidth on this GPU: {copy_gbps:.0f} GB/s")
    rec = Recorder(peak_bw, args.measured_gbps)
    cpu = not args.no_cpu
    token_counts = [1, 512, 4096] if args.quick else [1, 512, 4096, 16384]
    Ns = [128, 512, 1024] if args.quick else [128, 512, 1024, 2048, 4096]
    for model, cfg in MODELS.items():
        if args.only in (None, "rmsnorm"):
            bench_rmsnorm(rec, model, cfg["hidden"], token_counts, cpu=cpu)
        if args.only in (None, "softmax"):
            bench_softmax(rec, model, [(cfg["heads"] * n, n) for n in (128, 512, 2048)] + [(4096, 4096)], cpu=cpu)
        if args.only in (None, "attention"):
            bench_attention(rec, model, cfg["heads"], cfg["head_dim"], Ns, causal=True,
                            cpu_max_n=1024 if cpu else 0)
    rec.speedups()
    rec.write(args.out)
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True).stdout.strip()
    except OSError:
        driver = "unknown"
    with open(os.path.splitext(args.out)[0] + "_env.txt", "w") as f:
        f.write(f"gpu={name}\npeak_gbps={peak_bw}\nmeasured_gbps_used={args.measured_gbps}\n"
                f"copy_gbps_this_run={copy_gbps:.1f}\nl2={'cold (256 MB write flush before each timed run)' if FLUSH_MODE else 'warm'}\npeak_fp32_tflops={peak_tf}\ntorch={torch.__version__}\n"
                f"cuda={torch.version.cuda}\ndriver={driver}\n")


if __name__ == "__main__":
    main()
