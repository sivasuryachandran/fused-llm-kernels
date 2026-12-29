"""Long-row softmax accuracy study: error and speed of four ways to accumulate each thread's sum.

    python bench/softmax_accuracy.py                         # all variants, accuracy + timing, on the GPU
    python bench/softmax_accuracy.py --variants serial       # baseline only
    python bench/softmax_accuracy.py --backend numpy --no-timing   # CPU preview with tests/numpy_port.py

Variants (csrc/softmax.cu, online_softmax_acc_kernel): serial (the current kernel, bit-identical to fk.softmax),
kahan (Neumaier-compensated float sum), pairwise (chunks of 8 in a binary tree), fp64 (double accumulator).
Everything else in the kernel is shared, so a change in error comes from the per-thread sum alone.

Accuracy: 64 rows per shape, columns 4K..256K, three input distributions, seeds 0..4 (inputs made on the CPU with a
seeded torch.Generator, so every backend and variant sees the same numbers). The reference is torch.softmax in
float64 of the same float32 input. PyTorch's own float32 softmax is measured on the same inputs as a yardstick.

Metrics per (variant, distribution, columns, seed):
  max_rel, mean_rel   |y - ref| / ref over elements with ref >= REL_FLOOR (1e-30; smaller outputs are near or below
                      float32's normal range, where relative error stops meaning anything). excluded_frac says how
                      many elements that floor dropped.
  max_abs             max |y - ref|, the metric of the earlier F3 result (1.36e-6 at 262K columns)
  rowsum_max/mean     |sum(y) - 1| per row, summed in float64. y_i = e_i / s, so this mostly measures the error in s,
                      the quantity the variants change.
Expected floor that no accumulator can remove: x - m is rounded to float before expf, an absolute error up to about
|x - m| * 2^-24 in the exponent, which is a relative error of the same size in that output. With |x - m| up to ~50
(normal * 5 at 256K columns) that is ~3e-6 relative for the smallest outputs. max_rel can therefore stay high even
when the sum is fixed; rowsum and max_abs (dominated by the largest outputs, where x - m is small) show the sum.

Timing (--timing, GPU only): rows = 512 MiB / (4 * cols), the same size rule as the G1 row-length sweep, so every
shape fills the GPU; median of 100 CUDA-event-timed runs after 10 warm-ups (bench.time_ms). Bandwidth is counted as
8 bytes per element (read x once, write y once): the minimum traffic, the convention of the README and G1. The real
DRAM traffic is higher on long rows (F4: the online kernel reads the row twice), so gbs is a lower bound on traffic.

Output: one CSV (accuracy rows, then timing rows with dist = "timing"), a markdown summary and a log-log plot.
"""
import argparse
import os
import platform
import statistics
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))

COLS = (4096, 8192, 16384, 32768, 65536, 131072, 262144)
DISTS = ("uniform", "normal5", "hard")
VARIANTS = ("serial", "kahan", "pairwise", "fp64")
ROWS = 64
SEEDS = (0, 1, 2, 3, 4)
REL_FLOOR = 1e-30
N_OUTLIERS = 8


def make_input(dist, rows, cols, seed):
    """float32 [rows, cols] on the CPU, reproducible from (dist, cols, seed)."""
    g = torch.Generator().manual_seed(1_000_003 * seed + cols + {"uniform": 0, "normal5": 1, "hard": 2}[dist])
    if dist == "uniform":   # U[-1, 1]: terms within a factor e^2 of each other, the gentlest case
        return torch.rand(rows, cols, generator=g) * 2 - 1
    if dist == "normal5":   # 5 * N(0, 1): terms spread over ~e^50, a few large ones dominate each sum
        return 5 * torch.randn(rows, cols, generator=g)
    if dist == "hard":      # N(0, 1) plus 8 outliers per row at 20 + U[0, 5]: the outliers hold almost all the mass,
        x = torch.randn(rows, cols, generator=g)  # every ordinary output is ~e^-20 of them, and the running max
        pos = torch.stack([torch.randperm(cols, generator=g)[:N_OUTLIERS] for _ in range(rows)])  # jumps by ~20 when
        x.scatter_(1, pos, 20 + 5 * torch.rand(rows, N_OUTLIERS, generator=g))  # a thread meets an outlier, which
        return x                                    # exercises the rescale path (and the Kahan rescale trap)
    raise ValueError(dist)


def errors(y, ref):
    """y float32, ref float64, same device. Returns the metric dict (python floats)."""
    y64 = y.double()
    d = (y64 - ref).abs()
    keep = ref >= REL_FLOOR
    rel = d[keep] / ref[keep]
    rs = (y64.sum(-1) - 1).abs()
    return dict(max_rel=rel.max().item(), mean_rel=rel.mean().item(), max_abs=d.max().item(),
                rowsum_max=rs.max().item(), rowsum_mean=rs.mean().item(),
                excluded_frac=1 - keep.double().mean().item())


def impls(backend):
    """name -> function(float32 tensor on the backend's device) -> float32 tensor."""
    if backend == "cuda":
        import fused_kernels as fk

        out = {v: (lambda x, v=v: fk.softmax_variant(x, v)) for v in VARIANTS}
        out["pytorch"] = lambda x: torch.softmax(x, -1)
        return out
    from numpy_port import online_softmax_variant_port

    out = {v: (lambda x, v=v: torch.from_numpy(online_softmax_variant_port(x.numpy(), v))) for v in VARIANTS}
    out["pytorch-cpu"] = lambda x: torch.softmax(x, -1)  # PyTorch's CPU kernel, not its GPU kernel
    return out


def run_accuracy(backend, variants, cols_list, dists, seeds, rows, rec):
    dev = "cuda" if backend == "cuda" else "cpu"
    fns = impls(backend)
    names = [v for v in variants] + [n for n in fns if n.startswith("pytorch")]
    for dist in dists:
        for cols in cols_list:
            for seed in seeds:
                x = make_input(dist, rows, cols, seed).to(dev)
                ref = torch.softmax(x.double(), -1)
                for name in names:
                    t0 = time.perf_counter()
                    y = fns[name](x)
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    e = errors(y, ref)
                    rec.append(dict(impl=name, dist=dist, cols=cols, seed=seed, rows=rows, **e))
                    print(f"{dist:8s} {cols:7d} seed {seed} {name:11s} max_rel {e['max_rel']:.2e} "
                          f"max_abs {e['max_abs']:.2e} rowsum {e['rowsum_max']:.2e} "
                          f"({time.perf_counter() - t0:.1f}s)", flush=True)
                del x, ref


def run_timing(variants, cols_list, rec, target_bytes=512 << 20, warmup=10, reps=100):
    from bench import time_ms  # CUDA events around each run, median

    fns = impls("cuda")
    names = list(variants) + ["pytorch"]
    for cols in cols_list:
        rows = max(1, target_bytes // (4 * cols))
        x = torch.randn(rows, cols, device="cuda")
        nbytes = 8 * rows * cols  # read x once + write y once (minimum traffic)
        for name in names:
            fn = fns[name]
            t = time_ms(lambda: fn(x), warmup=warmup, reps=reps, flush=None)
            ms = float(t)
            st = getattr(t, "stats", {})
            rec.append(dict(impl=name, dist="timing", cols=cols, seed="", rows=rows, time_ms=ms,
                            gbs=nbytes / (ms * 1e-3) / 1e9, bytes=nbytes, iqr_ms=st.get("ms_iqr", "")))
            print(f"timing {cols:7d} x {rows:6d} {name:9s} {ms:.4f} ms  {nbytes / (ms * 1e-3) / 1e9:6.1f} GB/s",
                  flush=True)
        del x
        torch.cuda.empty_cache()


FIELDS = ["impl", "dist", "cols", "seed", "rows", "max_rel", "mean_rel", "max_abs", "rowsum_max", "rowsum_mean",
          "excluded_frac", "time_ms", "gbs", "bytes", "iqr_ms"]


def write_csv(path, rec):
    import csv

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rec:
            w.writerow(r)


def summarize(rec):
    """Per (dist, cols, impl): worst over seeds of max_rel / max_abs / rowsum_max, mean over seeds of mean_rel."""
    acc = {}
    for r in rec:
        if r["dist"] == "timing":
            continue
        acc.setdefault((r["dist"], r["cols"], r["impl"]), []).append(r)
    out = {}
    for k, rs in acc.items():
        out[k] = dict(max_rel=max(r["max_rel"] for r in rs), mean_rel=statistics.mean(r["mean_rel"] for r in rs),
                      max_abs=max(r["max_abs"] for r in rs), rowsum_max=max(r["rowsum_max"] for r in rs),
                      n=len(rs))
    return out


def write_md(path, rec, header):
    s = summarize(rec)
    impls_seen = sorted({k[2] for k in s}, key=lambda n: (n.startswith("pytorch"), n))
    lines = [header, ""]
    for metric, title in (("rowsum_max", "Worst row-sum error |sum(y) - 1| over seeds"),
                          ("max_abs", "Worst max absolute error over seeds"),
                          ("max_rel", f"Worst max relative error over seeds (outputs >= {REL_FLOOR:g})")):
        lines += [f"### {title}", ""]
        for dist in DISTS:
            cols_seen = sorted({k[1] for k in s if k[0] == dist})
            if not cols_seen:
                continue
            lines += [f"**{dist}**", "", "| cols | " + " | ".join(impls_seen) + " |",
                      "| ---: | " + " | ".join("---:" for _ in impls_seen) + " |"]
            for c in cols_seen:
                lines.append(f"| {c:,} | " + " | ".join(
                    f"{s[(dist, c, i)][metric]:.2e}" if (dist, c, i) in s else "" for i in impls_seen) + " |")
            lines.append("")
    tim = [r for r in rec if r["dist"] == "timing"]
    if tim:
        names = sorted({r["impl"] for r in tim}, key=lambda n: (n.startswith("pytorch"), n))
        base = {r["cols"]: r["time_ms"] for r in tim if r["impl"] == "serial"}
        lines += ["### Timing (median of 100, warm; GB/s counts 8 bytes per element)", "",
                  "| cols | rows | " + " | ".join(f"{n} ms (GB/s, vs serial)" for n in names) + " |",
                  "| ---: | ---: | " + " | ".join("---:" for _ in names) + " |"]
        for c in sorted({r["cols"] for r in tim}):
            row = {r["impl"]: r for r in tim if r["cols"] == c}
            cells = []
            for n in names:
                r = row.get(n)
                if r is None:
                    cells.append("")
                    continue
                rel = f", {r['time_ms'] / base[c]:.2f}x" if c in base else ""
                cells.append(f"{r['time_ms']:.3f} ({r['gbs']:.0f}{rel})")
            lines.append(f"| {c:,} | {next(iter(row.values()))['rows']:,} | " + " | ".join(cells) + " |")
        lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def plot(path, rec, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = summarize(rec)
    names = sorted({k[2] for k in s}, key=lambda n: (n.startswith("pytorch"), n))
    style = {"serial": ("#1f77b4", "o"), "kahan": ("#d62728", "s"), "pairwise": ("#2ca02c", "^"),
             "fp64": ("#9467bd", "D"), "pytorch": ("#555555", "x"), "pytorch-cpu": ("#555555", "x")}
    metrics = (("rowsum_max", "worst |sum(y) - 1|"), ("max_abs", "worst max |y - ref|"), ("max_rel", "worst max relative error"))
    fig, axes = plt.subplots(len(metrics), len(DISTS), figsize=(15, 11), squeeze=False)
    for i, (metric, ylabel) in enumerate(metrics):
        for j, dist in enumerate(DISTS):
            ax = axes[i][j]
            for n in names:
                pts = sorted((k[1], v[metric]) for k, v in s.items() if k[0] == dist and k[2] == n)
                if pts:
                    c, mk = style.get(n, ("#000000", "."))
                    ax.loglog([p[0] for p in pts], [max(p[1], 1e-12) for p in pts], marker=mk, color=c, label=n,
                              linestyle="--" if n.startswith("pytorch") else "-", linewidth=1.5, markersize=5)
            ax.set_xscale("log", base=2)
            ax.grid(True, which="both", alpha=0.3)
            if i == 0:
                ax.set_title(dist)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == len(metrics) - 1:
                ax.set_xlabel("columns per row")
    axes[0][0].legend(fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("cuda", "numpy"), default="cuda")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--cols", nargs="+", type=int, default=list(COLS))
    ap.add_argument("--dists", nargs="+", default=list(DISTS), choices=DISTS)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--rows", type=int, default=ROWS)
    ap.add_argument("--no-accuracy", action="store_true")
    ap.add_argument("--no-timing", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "softmax_accuracy"),
                    help="path prefix: writes <out>.csv, <out>.md, <out>.png")
    a = ap.parse_args()
    if a.backend == "cuda" and not torch.cuda.is_available():
        sys.exit("--backend cuda needs a GPU; use --backend numpy for the CPU preview")

    rec = []
    if not a.no_accuracy:
        run_accuracy(a.backend, a.variants, a.cols, a.dists, a.seeds, a.rows, rec)
    if not a.no_timing and a.backend == "cuda":
        run_timing(a.variants, a.cols, rec)

    if a.backend == "cuda":
        where = (f"{torch.cuda.get_device_name()}, CUDA {torch.version.cuda}, PyTorch {torch.__version__}, "
                 f"`fk.softmax_variant` (GPU kernels)")
    else:
        where = (f"CPU preview: tests/numpy_port.py (float32 NumPy port of the kernels, numpy exp instead of CUDA "
                 f"expf), PyTorch {torch.__version__} CPU softmax as the yardstick, {platform.machine()}. "
                 f"Not GPU results.")
    header = (f"## Long-row softmax accuracy\n\nWhere: {where}. Rows {a.rows}, seeds {a.seeds}, reference: "
              f"torch.softmax in float64 of the same float32 input. Generated by bench/softmax_accuracy.py.")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    write_csv(a.out + ".csv", rec)
    write_md(a.out + ".md", rec, header)
    if any(r["dist"] != "timing" for r in rec):
        plot(a.out + ".png", rec, "Softmax error vs row length" + ("" if a.backend == "cuda" else " (CPU NumPy preview)"))
    print("wrote", a.out + ".csv", a.out + ".md", a.out + ".png")


if __name__ == "__main__":
    main()
