"""Follow-up measurements G1-G21: one function per item, one flag per item. The predictions for every item were
committed before this ran: results/gap_predictions.md.

    python bench/gaps.py --g1            # one item
    python bench/gaps.py --g1 --g3       # several, in the order given on the command line
    scripts/run_gaps.sh                  # everything, in order, one log per item under logs/gaps_run/

Rules every item follows:
- Every timed result is also checked against a float64 reference, with the same bound the tests use. A fast but
  wrong result is a failure: the item exits 1 and its output has a `correct` column saying which row failed.
- Nothing here overwrites an older results file. New results go to new files.
- An item that can't run (for example Nsight without counter permission) exits 3 and writes the reason to
  logs/gaps_run/SKIPPED.md.
Exit codes: 0 pass, 1 fail (including a correctness failure), 3 skipped.
"""
import argparse
import csv
import math
import os
import re
import statistics
import subprocess
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import bench as B  # noqa: E402  (time_ms, Timing, flush, existing sweeps)
import fused_kernels as fk  # noqa: E402
from reference import attention_ref, attention_ref_per_head, rmsnorm_ref, softmax_ref  # noqa: E402

LOG_DIR = "logs/gaps_run"
PASS, FAIL, SKIP = 0, 1, 3

# Correctness bounds: the same numbers the tests use (tests/test_*.py).
SOFTMAX_TOL = 1e-6        # max abs error, test_softmax.py
RMSNORM_TOL = 1e-5        # max error relative to the row's largest |output|, test_rmsnorm.py
ATTN_TOL = 2e-5           # max abs error, test_attention.py
ATTN_TOL_N4096 = 5 * ATTN_TOL  # test_attention.py uses 5 x ATOL at N = 4,096


def attn_tol(N):
    return ATTN_TOL if N <= 2048 else ATTN_TOL_N4096


# ------------------------------------------------------------------------------------------ helpers
def write_csv(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {path}")


def write_md(path, lines):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    open(path, "w").write("\n".join(lines) + "\n")
    print(f"wrote {path}")


def skipped(item, reason):
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, "SKIPPED.md"), "a") as f:
        f.write(f"- **{item}** ({time.strftime('%Y-%m-%d %H:%M')}): {reason}\n")
    print(f"SKIPPED {item}: {reason}")
    return SKIP


def ncu_status():
    """'OK', or the reason Nsight can't run. run_gaps.sh writes the probe result; standalone runs probe here."""
    path = os.path.join(LOG_DIR, "NCU_STATUS")
    if os.path.exists(path):
        return open(path).read().strip()
    try:
        out = subprocess.run(["ncu", "--metrics", "gpu__time_duration.sum", "-c", "1", sys.executable, "-c",
                              "import torch; (torch.ones(1024, device='cuda') + 1).sum().item()"],
                             capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"ncu not usable: {e}"
    text = out.stdout + out.stderr
    if "ERR_NVGPUCTRPERM" in text:
        return "ERR_NVGPUCTRPERM: no permission to read GPU performance counters (see GPU_RUNBOOK.md section 5)"
    return "OK" if "gpu__time_duration.sum" in text else "ncu probe failed: " + text[-300:]


def spread(t, prefix=""):
    """min / max / IQR / std columns from a B.Timing (the median itself is the Timing's value)."""
    return {f"{prefix}{k}": v for k, v in t.stats.items() if k != "n_reps"}


def cuda_kernels(fn, iters=1, trace=None):
    """Run fn under torch.profiler and return [(kernel name, start_us, duration_us)] for GPU activity, in order."""
    from torch.profiler import ProfilerActivity, profile
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    if trace:
        prof.export_chrome_trace(trace)
    out = []
    for e in prof.events():
        if "CUDA" in str(getattr(e, "device_type", "")):
            out.append((e.name, e.time_range.start, e.time_range.elapsed_us()))
    if not out:  # fallback if this PyTorch version doesn't expose GPU events individually: totals, no timeline
        for e in prof.key_averages():
            us = getattr(e, "self_device_time_total", 0) or getattr(e, "self_cuda_time_total", 0)
            if us > 0 and e.count:
                out += [(e.key, 0.0, us / e.count)] * e.count
        print("note: per-kernel start times not available from this profiler; timeline gaps will read 0")
    return sorted(out, key=lambda k: k[1])


def per_kernel_table(kernels, iters):
    """{name: (calls per iteration, total us per iteration)}"""
    agg = {}
    for name, _, dur in kernels:
        c, t = agg.get(name, (0, 0.0))
        agg[name] = (c + 1, t + dur)
    return {n: (c / iters, t / iters) for n, (c, t) in agg.items()}


def gpu_name_line():
    return (f"GPU: {torch.cuda.get_device_name()} | torch {torch.__version__} (CUDA {torch.version.cuda}) | "
            f"date {time.strftime('%Y-%m-%d')}")


def fp32_lanes_per_sm():
    # FP32 lanes per SM by compute capability (CUDA C Programming Guide, arithmetic instruction throughput table).
    return {(7, 5): 64, (8, 0): 64, (8, 6): 128, (8, 9): 128, (9, 0): 128}.get(torch.cuda.get_device_capability(), 128)


def attention_flops(BH, N, D, causal):
    return B.attention_flops(BH, N, D, causal)


def qkv(BH, N, D, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return tuple(torch.randn(BH, N, D, device="cuda", generator=g) for _ in range(3))


def attn_err(out, q, k, v, causal):
    return (out.double() - attention_ref_per_head(q, k, v, causal)).abs().max().item()


def unfused_attention(q, k, v, causal):
    """The explicit-matmul (cuBLAS) path, exactly as bench.py times it: materializes the N x N scores."""
    N, D = q.shape[-2], q.shape[-1]
    s = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / D ** 0.5)
    if causal:
        s = s.masked_fill(torch.ones(N, N, dtype=torch.bool, device="cuda").triu(1), float("-inf"))
    return torch.matmul(torch.softmax(s, -1), v)


# ------------------------------------------------------------------------------------------ G1
def g1():
    """Long-row softmax: online vs 3-pass, 2K-256K columns, warm and cold. Prediction committed earlier in
    results/softmax_rowlen_prediction.md (and restated in gap_predictions.md)."""
    ok, _ = B.flush_check()
    if not ok:
        return FAIL
    peak, _ = B.gpu_specs(torch.cuda.get_device_name())
    copy = B.measure_copy_gbps()
    rows = B.softmax_rowlen(peak, copy, "results/softmax_rowlen.csv")
    subprocess.run([sys.executable, os.path.join(HERE, "softmax_rowlen_plot.py")], check=False)
    return PASS if all(r["correct"] for r in rows) else FAIL


# ------------------------------------------------------------------------------------------ G2
def g2():
    """Which kernel(s) F.scaled_dot_product_attention really launches for fp32 at the benchmark's shapes."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    flags = {}
    for f in ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled", "cudnn_sdp_enabled"):
        if hasattr(torch.backends.cuda, f):
            flags[f] = getattr(torch.backends.cuda, f)()
    md = ["# Which SDPA backend PyTorch uses for the fp32 attention baseline (G2)", "", gpu_name_line(), "",
          "Backend flags (True = PyTorch is allowed to pick it):", ""]
    md += [f"- `torch.backends.cuda.{k}()` = {v}" for k, v in flags.items()]
    md += ["", "## Kernels launched by `F.scaled_dot_product_attention(q, k, v, is_causal=True)`, fp32, one call", "",
           "| Model | Shape | Kernels (name × calls) | GPU time (µs) |", "| --- | --- | --- | ---: |"]
    for model, cfg in B.MODELS.items():
        BH, D = cfg["heads"], cfg["head_dim"]
        for N in (128, 512, 1024, 2048, 4096):
            q, k, v = qkv(BH, N, D)
            ks = cuda_kernels(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))
            tab = per_kernel_table(ks, 1)
            names = "<br>".join(f"`{n[:110]}` × {c:g}" for n, (c, _) in tab.items())
            md.append(f"| {model} | BH{BH} N{N} D{D} causal | {names} | {sum(t for _, t in tab.values()):.1f} |")
            del q, k, v
    md += ["", "## Which backends accept fp32 at all (each forced on its own, TinyLlama BH32 N2048 D64 causal)", "",
           "| Backend | Result |", "| --- | --- |"]
    q, k, v = qkv(32, 2048, 64)
    ref = attention_ref_per_head(q, k, v, True)
    for name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"):
        be = getattr(SDPBackend, name, None)
        if be is None:
            md.append(f"| {name} | not in this PyTorch version |")
            continue
        try:
            with sdpa_kernel(be):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                torch.cuda.synchronize()
            err = (out.double() - ref).abs().max().item()
            md.append(f"| {name} | runs; max abs error vs float64 {err:.2e} |")
        except RuntimeError as e:
            md.append(f"| {name} | refuses: {str(e).splitlines()[0][:160]} |")
    write_md("results/sdpa_backend.md", md)
    return PASS


# ------------------------------------------------------------------------------------------ G3
def g3(runs=3):
    """Run-to-run spread: the main benchmark 3 times. bench.py now writes min/max/IQR/std next to every median."""
    run_dir = os.path.join(LOG_DIR, "bench_runs")
    os.makedirs(run_dir, exist_ok=True)
    rows = []
    for i in range(1, runs + 1):
        out = os.path.join(run_dir, f"bench_run{i}.csv")
        rc = subprocess.run([sys.executable, os.path.join(HERE, "bench.py"), "--no-cpu", "--out", out]).returncode
        if rc != 0:
            return FAIL
        for r in csv.DictReader(open(out)):
            r["run"] = i
            rows.append(r)
    tol = {"add_rmsnorm": 1e-5, "softmax": SOFTMAX_TOL, "attention": ATTN_TOL}  # abs error, outputs are O(1)
    bad = 0
    for r in rows:
        e = r.get("max_err_vs_fp64")
        r["correct"] = "" if not e else (float(e) <= tol[r["kernel"]])
        bad += r["correct"] is False
    write_csv("results/bench_spread.csv", rows)
    # Across-run spread of the medians, per case.
    groups = {}
    for r in rows:
        groups.setdefault((r["kernel"], r["impl"], r["model"], r["shape"]), []).append(float(r["ms"]))
    md = ["# Run-to-run spread (G3)", "", gpu_name_line(), "",
          f"The main benchmark (`bench.py --no-cpu`) run {runs} times in a row. Each run's `ms` is a median of 100 "
          "timed calls (30 for attention); within-run min/max/IQR/std are in `results/bench_spread.csv`.", "",
          "| Kernel | Impl | Model | Shape | Medians of the runs (µs) | Spread (max − min) / median |",
          "| --- | --- | --- | --- | --- | ---: |"]
    worst = 0.0
    for (kern, impl, model, shape), ms in groups.items():
        med = statistics.median(ms)
        sp = (max(ms) - min(ms)) / med
        worst = max(worst, sp)
        md.append(f"| {kern} | {impl} | {model} | {shape} | {' / '.join(f'{m * 1e3:.1f}' for m in ms)} | {100 * sp:.1f}% |")
    md += ["", f"Largest across-run spread: {100 * worst:.1f}%. Rows failing the float64 check: {bad}."]
    write_md("results/bench_spread.md", md)
    return FAIL if bad else PASS


# ------------------------------------------------------------------------------------------ G4
def g4():
    """Nsight DRAM bytes at 4,096 x 2,048 for fused add+RMSNorm and PyTorch's unfused path, next to the hand count."""
    st = ncu_status()
    if st != "OK":
        return skipped("G4 Nsight at 4K tokens", st)
    import ncu_bytes
    cases = [("add_rmsnorm", "ours_fused", "4096x2048", "--kernel add_rmsnorm --rows 4096 --H 2048",
              "regex:rmsnorm_vec4_kernel"),
             ("add_rmsnorm", "torch_unfused", "4096x2048", "--kernel torch_rmsnorm --rows 4096 --H 2048", None)]
    ncu_bytes.main(cases, out="results/ncu_bytes_4k.csv")
    # Correctness of what was profiled (same inputs as profile_one: randn, w in [0, 1)).
    x, r, w = (torch.randn(4096, 2048, device="cuda"), torch.randn(4096, 2048, device="cuda"),
               torch.rand(2048, device="cuda"))
    ref, _ = rmsnorm_ref(x, w, 1e-6, residual=r)
    scale = ref.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    e1 = ((fk.add_rmsnorm(x, r.clone(), w, 1e-6).double() - ref).abs() / scale).max().item()
    e2 = ((F.rms_norm(x + r, (2048,), w, 1e-6).double() - ref).abs() / scale).max().item()
    print(f"correctness at 4096x2048: fused {e1:.2e}, torch {e2:.2e} (bound {RMSNORM_TOL})")
    return PASS if max(e1, e2) <= RMSNORM_TOL else FAIL


# ------------------------------------------------------------------------------------------ G5
def g5():
    """How many kernels PyTorch's unfused add + RMSNorm launches on the installed version."""
    H, n = 2048, 4096
    x, r, w = torch.randn(n, H, device="cuda"), torch.randn(n, H, device="cuda"), torch.rand(H, device="cuda") + 0.5
    md = ["# Kernels launched by PyTorch's unfused add + RMSNorm (G5)", "", gpu_name_line(), "",
          f"`F.rms_norm` available: {hasattr(F, 'rms_norm')}. Shape {n} × {H}, fp32, one call, after one warm-up call.", ""]
    for label, fn in (("x + r", lambda: x + r),
                      ("F.rms_norm(h)", lambda: F.rms_norm(x, (H,), w, 1e-6)),
                      ("F.rms_norm(x + r) (the baseline bench.py times)", lambda: F.rms_norm(x + r, (H,), w, 1e-6))):
        tab = per_kernel_table(cuda_kernels(fn), 1)
        md += [f"## {label}: {sum(c for c, _ in tab.values()):g} kernel launches", "",
               "| Kernel | Calls | GPU time (µs) |", "| --- | ---: | ---: |"]
        md += [f"| `{k[:120]}` | {c:g} | {t:.1f} |" for k, (c, t) in tab.items()]
        md.append("")
    ref, _ = rmsnorm_ref(x, w, 1e-6, residual=r)
    err = ((F.rms_norm(x + r, (H,), w, 1e-6).double() - ref).abs() / ref.abs().amax(-1, keepdim=True)).max().item()
    md.append(f"Correctness of the timed baseline vs float64: {err:.2e} (bound {RMSNORM_TOL}).")
    write_md("results/torch_kernel_count.md", md)
    return PASS if err <= RMSNORM_TOL else FAIL


# ------------------------------------------------------------------------------------------ G6
def g6():
    """The cold-vs-warm table again, on the installed PyTorch version. The old file is kept as it was."""
    ok, _ = B.flush_check()
    if not ok:
        return FAIL
    peak, _ = B.gpu_specs(torch.cuda.get_device_name())
    B.cold_vs_warm(peak, "results/cold_vs_warm_v2.csv")
    # cold_vs_warm only times. Check every timed implementation once against float64, at the same sizes.
    H, rows, bad = 2048, [], 0
    for n in (1024, 2048, 4096, 8192, 16384):
        x, r0, w = torch.randn(n, H, device="cuda"), torch.randn(n, H, device="cuda"), torch.rand(H, device="cuda") + 0.5
        ref, _ = rmsnorm_ref(x, w, 1e-6, residual=r0)
        sc = ref.abs().amax(-1, keepdim=True)
        for impl, out in (("ours_fused", fk.add_rmsnorm(x, r0.clone(), w, 1e-6)), ("torch_unfused", F.rms_norm(x + r0, (H,), w, 1e-6))):
            e = ((out.double() - ref).abs() / sc).max().item()
            rows.append(dict(kernel="add_rmsnorm", size=f"{n}x{H}", impl=impl, err=e, bound=RMSNORM_TOL, correct=e <= RMSNORM_TOL))
        x = 3 * torch.randn(n, H, device="cuda")
        ref = softmax_ref(x)
        for impl, out in (("ours_online", fk.softmax(x)), ("torch_softmax", torch.softmax(x, -1))):
            e = (out.double() - ref).abs().max().item()
            rows.append(dict(kernel="softmax", size=f"{n}x{H}", impl=impl, err=e, bound=SOFTMAX_TOL, correct=e <= SOFTMAX_TOL))
    for model, cfg in B.MODELS.items():
        for N in (128, 512, 1024, 2048, 4096):
            q, k, v = qkv(cfg["heads"], N, cfg["head_dim"])
            ref = attention_ref_per_head(q, k, v, True)
            for impl, out in (("ours_v2", fk.attention_version(q, k, v, True, 2)),
                              ("torch_sdpa", F.scaled_dot_product_attention(q, k, v, is_causal=True))):
                e = (out.double() - ref).abs().max().item()
                rows.append(dict(kernel="attention", size=f"{model} N{N}", impl=impl, err=e, bound=attn_tol(N), correct=e <= attn_tol(N)))
    bad = sum(not r["correct"] for r in rows)
    write_csv("results/cold_vs_warm_v2_correctness.csv", rows)
    return FAIL if bad else PASS


# ------------------------------------------------------------------------------------------ G7
def time_ms_prequeued(fn, reps=100, warmup=10, spin_cycles=2_000_000):
    """Warm timing, but a spin kernel (torch.cuda._sleep) is queued before the start event, so the CPU has time
    to queue all of fn's kernels before the GPU reaches them. Any CPU launch gap inside fn disappears from the
    measurement; the data stays warm because _sleep touches no memory."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(spin_cycles)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return B.Timing(times)


def gaps_in(kernels, exclude):
    """Busy vs idle GPU time over a list of kernels, leaving out the flush kernels."""
    ks = [k for k in kernels if k[0] not in exclude]
    if len(ks) < 2:
        return 0.0, 0.0
    busy = sum(d for _, _, d in ks)
    span = ks[-1][1] + ks[-1][2] - ks[0][1]
    return busy, span


def g7():
    """Why warm PyTorch add+RMSNorm at 1K tokens timed slower than cold (104.5 vs 61.4 µs in the old run)."""
    H, n = 2048, 1024
    x, r0, w = torch.randn(n, H, device="cuda"), torch.randn(n, H, device="cuda"), torch.rand(H, device="cuda") + 0.5
    fn = lambda: F.rms_norm(x + r0, (H,), w, 1e-6)
    ref, _ = rmsnorm_ref(x, w, 1e-6, residual=r0)
    err = ((fn().double() - ref).abs() / ref.abs().amax(-1, keepdim=True)).max().item()
    rows = []
    for rep in range(1, 6):
        for mode, t in (("warm", B.time_ms(fn, flush=None)), ("cold_write_flush", B.time_ms(fn, flush="write")),
                        ("cold_read_flush", B.time_ms(fn, flush="read")), ("warm_prequeued", time_ms_prequeued(fn))):
            rows.append(dict(repeat=rep, mode=mode, median_us=t * 1e3, **{k: v * 1e3 if k.startswith("ms") else v
                                                                          for k, v in t.stats.items()}))
    write_csv("results/warm_anomaly.csv", rows)
    # Timeline: what the GPU is doing in each mode. Flush kernels are identified by profiling a flush on its own.
    flush_names = {k[0] for k in cuda_kernels(lambda: B.l2_flush("write"))} | {k[0] for k in cuda_kernels(lambda: B.l2_flush("read"))}
    iters = 20
    tl = {}
    for mode, body in (("warm", fn), ("cold_write_flush", lambda: (B.l2_flush("write"), fn()))):
        ks = cuda_kernels(body, iters=iters, trace=os.path.join(LOG_DIR, f"warm_anomaly_trace_{mode}.json"))
        tab = per_kernel_table([k for k in ks if k[0] not in flush_names], iters)
        # busy/idle inside one iteration: group the non-flush kernels of each iteration (warm: consecutive blocks)
        own = [k for k in ks if k[0] not in flush_names]
        per_iter = max(1, round(len(own) / iters))
        busy_span = [gaps_in(own[i:i + per_iter], set()) for i in range(0, len(own), per_iter)]
        med = lambda xs: statistics.median(xs) if xs else 0.0  # no kernels recorded: report 0, don't crash
        tl[mode] = (tab, med([b for b, _ in busy_span]), med([s for _, s in busy_span]))
    md = ["# The warm-PyTorch anomaly at 1K tokens (G7)", "", gpu_name_line(), "",
          "`F.rms_norm(x + r)` at 1,024 × 2,048 fp32. The old run timed warm at 104.5 µs and cold at 61.4 µs.", "",
          "## Five repeats (median of 100 timed calls each, µs)", "",
          "| Repeat | Warm | Cold (write flush) | Cold (read flush) | Warm, kernels pre-queued behind a spin kernel |",
          "| ---: | ---: | ---: | ---: | ---: |"]
    for rep in range(1, 6):
        v = {r["mode"]: r["median_us"] for r in rows if r["repeat"] == rep}
        md.append(f"| {rep} | {v['warm']:.1f} | {v['cold_write_flush']:.1f} | {v['cold_read_flush']:.1f} | {v['warm_prequeued']:.1f} |")
    md += ["", "## Timeline (torch.profiler, 20 iterations per mode, flush kernels excluded)", ""]
    for mode, (tab, busy, span) in tl.items():
        md += [f"**{mode}**: per iteration the GPU spends {busy:.1f} µs running kernels over a {span:.1f} µs span "
               f"from the first kernel's start to the last kernel's end ({span - busy:.1f} µs idle between kernels).", "",
               "| Kernel | Calls per iteration | GPU time per iteration (µs) |", "| --- | ---: | ---: |"]
        md += [f"| `{k[:110]}` | {c:g} | {t:.1f} |" for k, (c, t) in tab.items()]
        md.append("")
    md += [f"Chrome traces: `{LOG_DIR}/warm_anomaly_trace_warm.json`, `{LOG_DIR}/warm_anomaly_trace_cold_write_flush.json`.",
           "", f"Correctness of the timed op vs float64: {err:.2e} (bound {RMSNORM_TOL})."]
    write_md("results/warm_anomaly.md", md)
    return PASS if err <= RMSNORM_TOL else FAIL


# ------------------------------------------------------------------------------------------ G8
def g8():
    """Attention v2 vs the unfused cuBLAS path at small N, plus where the unfused path spends its time."""
    BH, D, rows, brk, bad = 32, 64, [], [], 0
    for N in (128, 256, 512, 768, 1024):
        q, k, v = qkv(BH, N, D, seed=N)
        ref = attention_ref_per_head(q, k, v, True)
        res = {}
        for impl, fn in (("ours_v2", lambda: fk.attention_version(q, k, v, True, 2)),
                         ("unfused_cublas", lambda: unfused_attention(q, k, v, True))):
            t = B.time_ms(fn, reps=30)
            e = (fn().double() - ref).abs().max().item()
            ok = e <= attn_tol(N)
            bad += not ok
            res[impl] = t
            rows.append(dict(N=N, impl=impl, ms=t, **spread(t), err=e, correct=ok))
            tab = per_kernel_table(cuda_kernels(fn, iters=5), 5)
            for name, (c, us) in tab.items():
                brk.append(dict(N=N, impl=impl, kernel=name[:120], calls=c, gpu_us=us))
        rows[-2]["speedup_vs_unfused"] = res["unfused_cublas"] / res["ours_v2"]
    write_csv("results/attn_small_n.csv", rows)
    write_csv("results/attn_small_n_breakdown.csv", brk)
    return FAIL if bad else PASS


# ------------------------------------------------------------------------------------------ G9
class ClockSampler:
    """Samples SM clock, memory clock, temperature and power with nvidia-smi every 0.1 s in a thread."""

    def __init__(self):
        self.samples, self._stop = [], threading.Event()

    def _run(self):
        q = "clocks.sm,clocks.mem,temperature.gpu,power.draw"
        while not self._stop.is_set():
            out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits", "-i", "0"],
                                 capture_output=True, text=True).stdout.strip()
            try:
                self.samples.append([float(v) for v in out.split(",")])
            except ValueError:
                pass
            time.sleep(0.1)

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()


def g9():
    """Attention v2's % of fp32 peak at the SM clock actually measured while it ran, plus a summary of the clock
    log run_gaps.sh keeps for the whole run (logs/gaps_run/clocks.csv)."""
    BH, D, md, bad = 32, 64, [], 0
    props = torch.cuda.get_device_properties(0)
    lanes = props.multi_processor_count * fp32_lanes_per_sm()
    _, spec_tf = B.gpu_specs(torch.cuda.get_device_name())
    md += ["# Attention v2 against fp32 peak at the measured clock (G9)", "", gpu_name_line(), "",
           f"FP32 lanes: {props.multi_processor_count} SMs × {fp32_lanes_per_sm()} = {lanes}. "
           f"Peak at clock f = lanes × 2 FLOP (one FMA) × f. Spec peak used elsewhere: {spec_tf} TFLOP/s.", "",
           "| Shape | Median time (ms) | TFLOP/s | Median SM clock while timing (MHz) | Peak at that clock (TFLOP/s) | "
           "% of peak at measured clock | % of spec peak | Memory clock (MHz) | Max temp (°C) | Max power (W) |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for N in (2048, 4096):
        q, k, v = qkv(BH, N, D, seed=9)
        fn = lambda: fk.attention_version(q, k, v, True, 2)
        e = attn_err(fn(), q, k, v, True)
        bad += e > attn_tol(N)
        with ClockSampler() as cs:
            t0, ts = time.time(), []
            while time.time() - t0 < 4.0:  # long enough for the clock to settle and many samples to land
                ts.append(B.time_ms(fn, warmup=2, reps=10))
        t = statistics.median(ts)
        sm = statistics.median(s[0] for s in cs.samples)
        flops = attention_flops(BH, N, D, True)
        tf = flops / (t * 1e-3) / 1e12
        peak_at = lanes * 2 * sm * 1e6 / 1e12
        md.append(f"| BH{BH} N{N} D{D} causal | {t:.4f} | {tf:.2f} | {sm:.0f} | {peak_at:.1f} | {100 * tf / peak_at:.1f}% | "
                  f"{100 * tf / spec_tf:.1f}% | {statistics.median(s[1] for s in cs.samples):.0f} | "
                  f"{max(s[2] for s in cs.samples):.0f} | {max(s[3] for s in cs.samples):.0f} |")
        md.append(f"| (correctness) | max abs err vs float64 {e:.2e}, bound {attn_tol(N)} | | | | | | | | |")
    path = os.path.join(LOG_DIR, "clocks.csv")
    if os.path.exists(path):
        vals = []
        for line in open(path):
            p = [x.strip() for x in line.split(",")]
            try:
                vals.append([float(re.sub(r"[^0-9.]", "", x)) for x in p[1:5]])
            except ValueError:
                continue
        if vals:
            col = lambda i: [v[i] for v in vals]
            md += ["", f"## Whole-run clock log (`{path}`, {len(vals)} samples)", "",
                   "| | Min | Median | Max |", "| --- | ---: | ---: | ---: |",
                   *(f"| {name} | {min(col(i)):.0f} | {statistics.median(col(i)):.0f} | {max(col(i)):.0f} |"
                     for i, name in enumerate(["SM clock (MHz)", "Memory clock (MHz)", "Temperature (°C)", "Power (W)"]))]
    write_md("results/attn_peak_at_clock.md", md)
    return FAIL if bad else PASS


# ------------------------------------------------------------------------------------------ G10
def g10():
    """Attention accuracy at N = 4,096 (and 1,024 / 2,048 for the trend), float64 reference one head at a time."""
    rows, bad = [], 0
    for N in (1024, 2048, 4096):
        q, k, v = qkv(32, N, 64, seed=10 + N)
        for causal in (True, False):
            ref = attention_ref_per_head(q, k, v, causal)
            for ver in (1, 2, 3):
                d = fk.attention_version(q, k, v, causal, ver).double() - ref
                e = d.abs().max().item()
                ok = e <= attn_tol(N)
                bad += not ok
                rows.append(dict(N=N, causal=causal, version=ver, max_abs_err=e, mean_abs_err=d.abs().mean().item(),
                                 bound=attn_tol(N), correct=ok))
    md = ["# Attention accuracy at N = 4,096 against float64 (G10)", "", gpu_name_line(), "",
          "BH 32, D 64, inputs ~ N(0, 1). Reference in float64, computed one head at a time.", "",
          "| N | Causal | Version | Max abs error | Mean abs error | Bound | Pass |", "| ---: | --- | ---: | ---: | ---: | ---: | --- |"]
    md += [f"| {r['N']} | {r['causal']} | v{r['version']} | {r['max_abs_err']:.2e} | {r['mean_abs_err']:.2e} | {r['bound']:.0e} | "
           f"{'yes' if r['correct'] else 'NO'} |" for r in rows]
    write_md("results/attn_n4096_error.md", md)
    return FAIL if bad else PASS


# ------------------------------------------------------------------------------------------ G12
def g12(log=os.path.join(LOG_DIR, "01_build.log")):
    """Registers, shared memory and spills per kernel instantiation, from the -Xptxas -v build output."""
    import occupancy
    if not os.path.exists(log):
        return skipped("G12 registers", f"build log {log} not found (run the build step with FK_PTXAS_VERBOSE=1)")
    cap = torch.cuda.get_device_capability()
    arch = f"sm_{cap[0]}{cap[1]}"
    parsed = occupancy.parse(log, arch)
    if not parsed:
        return skipped("G12 registers", f"no ptxas lines for {arch} in {log}")
    try:
        nvcc = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()
    except OSError:  # nvcc not on PATH (e.g. /usr/local/cuda/bin missing): say so instead of crashing
        nvcc = ["not on PATH"]
    lim = occupancy.ARCH.get(arch)
    lines = [f"# ptxas -v per kernel instantiation ({arch})", f"# nvcc: {nvcc[-1] if nvcc else 'unknown'}",
             f"# torch {torch.__version__}, torch CUDA {torch.version.cuda}, GPU {torch.cuda.get_device_name()}",
             f"# source log: {log}", "",
             f"{'kernel':60s} {'regs':>5s} {'smem_B':>7s} {'spill_B':>8s} {'blocks/SM':>9s} {'theor_occ%':>10s}  limiter"]
    rows = []
    for name, regs, smem, spill in parsed:
        short = re.sub(r"\(anonymous namespace\)::|\(.*\)$", "", name)
        threads = next(v for k, v in occupancy.BLOCK.items() if k in name)
        blocks, occ, limiter = occupancy.occupancy(regs, smem, threads, lim) if lim else (0, 0.0, "unknown arch")
        lines.append(f"{short:60s} {regs:5d} {smem:7d} {spill:8d} {blocks:9d} {occ:10.1f}  {limiter}")
        rows.append(dict(kernel=short, threads_per_block=threads, registers=regs, smem_bytes=smem, spill_bytes=spill,
                         blocks_per_sm=blocks, theoretical_occupancy_pct=round(occ, 1), limited_by=limiter))
    write_md("results/registers.txt", lines)
    write_csv("results/occupancy_theoretical_v2.csv", rows)
    return PASS


def ptxas_row(pattern):
    """Look up one kernel instantiation in results/occupancy_theoretical_v2.csv (written by G12)."""
    path = "results/occupancy_theoretical_v2.csv"
    if not os.path.exists(path):
        return {}
    for r in csv.DictReader(open(path)):
        if re.search(pattern, r["kernel"]):
            return r
    return {}


# ------------------------------------------------------------------------------------------ G13
def g13():
    """v2 with expf vs v2 with __expf: time and accuracy."""
    rows, bad = [], 0
    for N in (1024, 2048, 4096):
        q, k, v = qkv(32, N, 64, seed=13 + N)
        ref = attention_ref_per_head(q, k, v, True)
        t = {}
        for impl, fn in (("v2_expf", lambda: fk.attention_version(q, k, v, True, 2)),
                         ("v2_fastexp", lambda: fk.attention_variant(q, k, v, True, 2, 32, True))):
            t[impl] = B.time_ms(fn, reps=30)
            e = (fn().double() - ref).abs().max().item()
            ok = e <= attn_tol(N)
            bad += not ok
            rows.append(dict(N=N, impl=impl, ms=t[impl], **spread(t[impl]), max_abs_err=e, bound=attn_tol(N), correct=ok))
        rows[-1]["speedup_vs_expf"] = t["v2_expf"] / t["v2_fastexp"]
    write_csv("results/attn_fastexp.csv", rows)
    return FAIL if bad else PASS


# ------------------------------------------------------------------------------------------ G14
def g14():
    """Where one huge entry, and a row of huge entries, break RMSNorm. Documents the limit; does not fix it."""
    H = 896
    w = torch.ones(H, device="cuda")
    mags = [10 ** (e / 10) for e in range(150, 206)]  # 1e15 to ~3.98e20, ten steps per decade
    rows = []
    for case in ("one huge entry", "every entry huge"):
        for mag in mags:
            g = torch.Generator(device="cuda").manual_seed(14)
            x = torch.randn(4, H, device="cuda", generator=g)
            if case == "one huge entry":
                x[:, 3] = mag
            else:
                x = x.sign() * mag
            ref, _ = rmsnorm_ref(x, w, 1e-6)
            for impl, y in (("rmsnorm", fk.rmsnorm(x, w, 1e-6)),
                            ("add_rmsnorm (residual = 0)", fk.add_rmsnorm(x, torch.zeros_like(x), w, 1e-6))):
                finite = bool(torch.isfinite(y).all())
                err = ((y.double() - ref).abs() / ref.abs().amax(-1, keepdim=True)).max().item() if finite else float("nan")
                state = ("NaN" if torch.isnan(y).any() else "inf" if not finite else
                         "all zeros" if bool((y == 0).all()) else "correct" if err < RMSNORM_TOL else "wrong")
                rows.append(dict(case=case, impl=impl, magnitude=mag, state=state, err=err))
    write_csv("results/rmsnorm_overflow.csv", rows)
    fmax = float(torch.finfo(torch.float32).max)
    md = ["# RMSNorm overflow limit (G14)", "", gpu_name_line(), "",
          f"fp32 max = {fmax:.3e}, so h² overflows once |h| > √max = {math.sqrt(fmax):.3e}, and the sum of H = {H} "
          f"squares once every |h| > √(max / H) = {math.sqrt(fmax / H):.3e}.", "",
          "| Case | Kernel | Largest magnitude still correct | First magnitude that fails | What the output becomes |",
          "| --- | --- | ---: | ---: | --- |"]
    for case in ("one huge entry", "every entry huge"):
        for impl in ("rmsnorm", "add_rmsnorm (residual = 0)"):
            rs = [r for r in rows if r["case"] == case and r["impl"] == impl]
            good = [r["magnitude"] for r in rs if r["state"] == "correct"]
            badr = [r for r in rs if r["state"] != "correct"]
            md.append(f"| {case} | {impl} | {max(good):.3g} | {badr[0]['magnitude']:.3g} | {badr[0]['state']} |"
                      if good and badr else f"| {case} | {impl} | {max(good) if good else '—'} | none in range | — |")
    md += ["", "Full sweep (10 magnitudes per decade): `results/rmsnorm_overflow.csv`. "
           "The README's Limitations line said \"entries above ~1e18\"."]
    write_md("results/rmsnorm_overflow.md", md)
    return PASS


# ------------------------------------------------------------------------------------------ G17
def g17():
    """v2 causal vs non-causal, D 32 vs 64, BH 32, N 2,048 / 4,096. Does causal skipping remove about half the work?"""
    rows, bad = [], 0
    for N in (2048, 4096):
        for D in (32, 64):
            q, k, v = qkv(32, N, D, seed=17 + N + D)
            t = {}
            for causal in (True, False):
                fn = lambda c=causal: fk.attention_version(q, k, v, c, 2)
                t[causal] = B.time_ms(fn, reps=30)
                e = attn_err(fn(), q, k, v, causal)
                ok = e <= attn_tol(N)
                bad += not ok
                rows.append(dict(N=N, D=D, causal=causal, ms=t[causal], **spread(t[causal]),
                                 tflops=attention_flops(32, N, D, causal) / (t[causal] * 1e-3) / 1e12,
                                 max_abs_err=e, correct=ok))
            nb = math.ceil(N / 64)  # query blocks of Br = 64 rows; causal block b loads keys 0 .. 64(b + 1)
            rows[-1]["time_ratio_noncausal_over_causal"] = t[False] / t[True]
            rows[-1]["key_tile_ratio_noncausal_over_causal"] = (nb * N) / sum(min(N, 64 * (b + 1)) for b in range(nb))
    write_csv("results/attn_causal_d.csv", rows)
    return FAIL if bad else PASS


# ------------------------------------------------------------------------------------------ G18
def g18():
    """v2 tile-size sweep Bc = 16, 32, 64: time, registers, spills, theoretical and achieved occupancy."""
    st = ncu_status()
    rows, bad = [], 0
    for Bc in (16, 32, 64):
        ptx = ptxas_row(rf"flash_attn_fwd_v2<64, {Bc}>")
        achieved = ""
        if st == "OK":
            import ncu_bytes
            (kk,) = ncu_bytes.run(f"--kernel attention_variant --version 2 --bc {Bc} --BH 32 --N 4096",
                                  "regex:flash_attn_fwd_v2", metrics=["sm__warps_active.avg.pct_of_peak_sustained_active"])
            achieved = round(kk.get("sm__warps_active.avg.pct_of_peak_sustained_active", 0), 1)
        for N in (2048, 4096):
            q, k, v = qkv(32, N, 64, seed=18 + N)
            fn = lambda: fk.attention_variant(q, k, v, True, 2, Bc)
            t = B.time_ms(fn, reps=30)
            e = attn_err(fn(), q, k, v, True)
            ok = e <= attn_tol(N)
            bad += not ok
            rows.append(dict(Bc=Bc, N=N, ms=t, **spread(t), registers=ptx.get("registers", ""),
                             spill_bytes=ptx.get("spill_bytes", ""), smem_bytes=ptx.get("smem_bytes", ""),
                             theoretical_occupancy_pct=ptx.get("theoretical_occupancy_pct", ""),
                             achieved_occupancy_pct_N4096=achieved, max_abs_err=e, correct=ok))
    write_csv("results/attn_tile_sweep.csv", rows)
    if st != "OK":
        skipped("G18 achieved occupancy column", st + " (timing, registers and theoretical occupancy still measured)")
    return FAIL if bad else PASS


# ------------------------------------------------------------------------------------------ G19
def g19():
    """Nsight on attention v2 at N = 128, 512, 2,048, 4,096: occupancy, eligible warps, issue rate, grid size."""
    st = ncu_status()
    if st != "OK":
        return skipped("G19 Nsight attention by N", st)
    import ncu_bytes
    metrics = ["sm__warps_active.avg.pct_of_peak_sustained_active", "sm__maximum_warps_per_active_cycle_pct",
               "smsp__warps_eligible.avg.per_cycle_active", "smsp__issue_active.avg.per_cycle_active",
               "smsp__issue_active.avg.pct_of_peak_sustained_active", "launch__grid_size",
               "launch__waves_per_multiprocessor", "sm__throughput.avg.pct_of_peak_sustained_elapsed",
               "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed", "gpu__time_duration.sum"]
    rows = []
    for N in (128, 512, 2048, 4096):
        (k,) = ncu_bytes.run(f"--kernel attention --version 2 --BH 32 --N {N}", "regex:flash_attn_fwd_v2", metrics=metrics)
        rows.append(dict(N=N, achieved_occupancy_pct=k.get(metrics[0]), theoretical_occupancy_pct=k.get(metrics[1]),
                         eligible_warps_per_scheduler=k.get(metrics[2]), issued_per_cycle_per_scheduler=k.get(metrics[3]),
                         issue_slot_busy_pct=k.get(metrics[4]), grid_blocks=k.get(metrics[5]),
                         waves_per_sm=k.get(metrics[6]), sm_throughput_pct=k.get(metrics[7]),
                         mem_throughput_pct=k.get(metrics[8]), ncu_time_us=k.get(metrics[9])))
    write_csv("results/ncu_attn_by_n.csv", rows)
    q, k_, v = qkv(32, 512, 64)
    e = attn_err(fk.attention_version(q, k_, v, True, 2), q, k_, v, True)
    return PASS if e <= ATTN_TOL else FAIL


# ------------------------------------------------------------------------------------------ G20
def g20():
    """Online softmax with one expf per element vs the original online kernel and 3-pass."""
    rows, bad = [], 0
    for r_, c_ in ((16384, 512), (65536, 2048)):
        x = 3 * torch.randn(r_, c_, device="cuda")
        ref = softmax_ref(x)
        t = {}
        for impl, fn in (("online", lambda: fk.softmax(x)), ("online_1exp", lambda: fk.softmax_1exp(x)),
                         ("3pass", lambda: fk.softmax3(x))):
            e = (fn().double() - ref).abs().max().item()
            ok = e <= SOFTMAX_TOL
            bad += not ok
            for mode, fl in (("cold", "write"), ("warm", None)):
                t[impl, mode] = B.time_ms(fn, flush=fl)
                rows.append(dict(shape=f"{r_}x{c_}", impl=impl, l2=mode, ms=t[impl, mode], **spread(t[impl, mode]),
                                 gbps_min_bytes=B.gbps(2 * r_ * c_ * 4, t[impl, mode]), max_abs_err=e, correct=ok))
        for r in rows[-6:]:
            r["speedup_vs_online"] = t["online", r["l2"]] / r["ms"]
    write_csv("results/softmax_expcount.csv", rows)
    return FAIL if bad else PASS


# ------------------------------------------------------------------------------------------ G21
def g21():
    """Split v1 -> v2's gain into the rescaling change and the tile-size change: v1/v2 x Bc 32/64."""
    rows, bad = [], 0
    for N in (2048, 4096):
        q, k, v = qkv(32, N, 64, seed=21 + N)
        ref = attention_ref_per_head(q, k, v, True)
        t = {}
        for ver in (1, 2):
            for Bc in (32, 64):
                fn = lambda ver=ver, Bc=Bc: fk.attention_variant(q, k, v, True, ver, Bc)
                t[ver, Bc] = B.time_ms(fn, reps=30)
                e = (fn().double() - ref).abs().max().item()
                ok = e <= attn_tol(N)
                bad += not ok
                rows.append(dict(N=N, version=ver, Bc=Bc, library_default=(ver, Bc) in ((1, 64), (2, 32)), ms=t[ver, Bc],
                                 **spread(t[ver, Bc]), max_abs_err=e, correct=ok))
        rows.append(dict(N=N, version="summary", Bc="",
                         total_v1_64_to_v2_32=t[1, 64] / t[2, 32],
                         rescale_effect_at_Bc32=t[1, 32] / t[2, 32], rescale_effect_at_Bc64=t[1, 64] / t[2, 64],
                         tile_effect_v1_64_to_32=t[1, 64] / t[1, 32], tile_effect_v2_64_to_32=t[2, 64] / t[2, 32]))
    write_csv("results/attn_v1v2_split.csv", rows)
    return FAIL if bad else PASS


ITEMS = {"g1": g1, "g2": g2, "g3": g3, "g4": g4, "g5": g5, "g6": g6, "g7": g7, "g8": g8, "g9": g9, "g10": g10,
         "g12": g12, "g13": g13, "g14": g14, "g17": g17, "g18": g18, "g19": g19, "g20": g20, "g21": g21}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, fn in ITEMS.items():
        ap.add_argument(f"--{name}", action="append_const", const=name, dest="items", help=fn.__doc__.split("\n")[0])
    a = ap.parse_args()
    if not a.items:
        ap.error("name at least one item, e.g. --g1")
    os.chdir(ROOT)
    os.makedirs(LOG_DIR, exist_ok=True)
    assert torch.cuda.is_available(), "needs a CUDA GPU"
    torch.backends.cuda.matmul.allow_tf32 = False  # fp32 everywhere, as in bench.py
    torch.backends.cudnn.allow_tf32 = False
    worst = PASS
    for name in a.items:
        print(f"===== {name}: {ITEMS[name].__doc__.splitlines()[0]}")
        try:
            rc = ITEMS[name]()
        except Exception as e:  # report and keep going; run_gaps.sh runs one item per process anyway
            import traceback
            traceback.print_exc()
            print(f"{name}: ERROR {type(e).__name__}: {e}")
            rc = FAIL
        print(f"===== {name}: {'PASS' if rc == PASS else 'SKIP' if rc == SKIP else 'FAIL'}")
        worst = FAIL if FAIL in (worst, rc) else (SKIP if SKIP in (worst, rc) else PASS)
        torch.cuda.empty_cache()
    sys.exit(worst)


if __name__ == "__main__":
    main()
