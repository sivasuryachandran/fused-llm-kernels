"""Roofline plot from measured numbers.

Preferred input: results/ncu_metrics.csv from scripts/ncu_all.sh (DRAM bytes, time and fp32 instruction
counts measured by Nsight Compute). Fallback: results/bench.csv from bench/bench.py (model-based bytes and
flops). Roofs come from the GPU spec sheet: pass --peak-gbps and --peak-tflops, or let it read
results/bench_env.txt.

    python bench/roofline.py                      # writes results/roofline.png and results/roofline_points.csv
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

UNIT_SCALE = {
    "byte": 1, "kbyte": 1e3, "mbyte": 1e6, "gbyte": 1e9,
    "nsecond": 1e-9, "usecond": 1e-6, "msecond": 1e-3, "second": 1,
    "inst": 1, "": 1, "%": 1, "register/thread": 1, "byte/block": 1, "kbyte/block": 1e3,
}


def num(s):
    return float(str(s).replace(",", ""))


def from_ncu(path):
    jobs = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            name, metric = r["Job"], r["Metric Name"]
            unit = r.get("Metric Unit", "").strip().lower()
            jobs.setdefault(name, {})[metric] = num(r["Metric Value"]) * UNIT_SCALE.get(unit, 1)
    pts = []
    for name, m in jobs.items():
        t = m["gpu__time_duration.sum"]
        flops = (m.get("smsp__sass_thread_inst_executed_op_fadd_pred_on.sum", 0)
                 + m.get("smsp__sass_thread_inst_executed_op_fmul_pred_on.sum", 0)
                 + 2 * m.get("smsp__sass_thread_inst_executed_op_ffma_pred_on.sum", 0))
        nbytes = m["dram__bytes.sum"]
        pts.append(dict(label=name, ai=flops / max(nbytes, 1), gflops=flops / t / 1e9, ms=t * 1e3,
                        gbps=nbytes / t / 1e9, occupancy=m.get("sm__warps_active.avg.pct_of_peak_sustained_active"),
                        source="ncu"))
    return pts


def model_flops(kernel, shape):
    if kernel == "add_rmsnorm":  # add, square-accumulate (fma), 2 muls per element
        rows, H = map(int, shape.split("x"))
        return 4 * rows * H
    if kernel == "softmax":  # max/rescale + sub + mul, exp counted as 1 (MUFU, not FMA pipe)
        rows, cols = map(int, shape.split("x"))
        return 5 * rows * cols
    return None


def from_bench(path, model, min_bytes=0):
    pts = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if not r["impl"].startswith("ours") or r["model"] != model:
                continue
            if num(r.get("bytes") or 0) < min_bytes:  # skip shapes that fit in L2: they measure cache, not DRAM
                continue
            flops = num(r["flops"]) if r.get("flops") else model_flops(r["kernel"], r["shape"])
            if not flops or not r.get("bytes"):
                continue
            ms = num(r["ms"])
            pts.append(dict(label=f"{r['kernel']} {r['impl'].replace('ours_', '')} {r['shape']}",
                            ai=flops / num(r["bytes"]), gflops=flops / (ms * 1e-3) / 1e9, ms=ms,
                            gbps=num(r["gbps"]), occupancy=None, source="model"))
    return pts


def read_env(path):
    env = {}
    if os.path.exists(path):
        for line in open(path):
            if "=" in line:
                k, v = line.strip().split("=", 1)
                env[k] = v
    return env


def plot(pts, peak_gbps, peak_tflops, title, out):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ridge = peak_tflops * 1e3 / peak_gbps
    xs = [10 ** (e / 20) for e in range(-60, 81)]  # AI from 1e-3 to 1e4 flop/byte
    ax.plot(xs, [min(peak_gbps * x, peak_tflops * 1e3) for x in xs], color="black", lw=1.6)
    ax.annotate(f"{peak_gbps:.0f} GB/s", xy=(xs[25], peak_gbps * xs[25]), rotation=33, fontsize=9,
                xytext=(2, 6), textcoords="offset points")
    ax.annotate(f"fp32 peak {peak_tflops:.1f} TFLOP/s", xy=(ridge * 1.3, peak_tflops * 1e3), fontsize=9,
                xytext=(0, 5), textcoords="offset points")
    ax.axvline(ridge, color="gray", ls=":", lw=1)
    markers = "osD^vP*Xh<>"
    for i, p in enumerate(pts):
        ax.scatter(p["ai"], p["gflops"], s=55, marker=markers[i % len(markers)], label=p["label"], zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP / DRAM byte)")
    ax.set_ylabel("Achieved GFLOP/s")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncu", default="results/ncu_metrics.csv")
    ap.add_argument("--bench", default="results/bench.csv")
    ap.add_argument("--model", default="tinyllama-1.1b", help="which model's shapes to plot from bench.csv")
    ap.add_argument("--peak-gbps", type=float)
    ap.add_argument("--peak-tflops", type=float, help="fp32 (non tensor core) peak")
    ap.add_argument("--out", default="results/roofline.png")
    ap.add_argument("--min-bytes", type=float, default=0,
                    help="bench.csv only: drop shapes moving fewer bytes, e.g. 1e8 to skip shapes that fit in L2")
    a = ap.parse_args()

    env = read_env(os.path.splitext(a.bench)[0] + "_env.txt")
    peak_gbps = a.peak_gbps or float(env.get("peak_gbps", "nan"))
    peak_tflops = a.peak_tflops or float(env.get("peak_fp32_tflops", "nan"))
    if peak_gbps != peak_gbps or peak_tflops != peak_tflops:
        raise SystemExit("pass --peak-gbps and --peak-tflops (spec-sheet values for your GPU)")

    if os.path.exists(a.ncu) and os.path.getsize(a.ncu) > 0:
        pts, src = from_ncu(a.ncu), "Nsight Compute measured"
    else:
        pts, src = from_bench(a.bench, a.model, a.min_bytes), "bench.py, model-based bytes, not Nsight"
    gpu = env.get("gpu", "GPU")
    plot(pts, peak_gbps, peak_tflops, f"Roofline: {gpu} ({src})", a.out)

    out_csv = os.path.splitext(a.out)[0] + "_points.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pts[0].keys()))
        w.writeheader()
        w.writerows(pts)
    for p in pts:
        bound = "memory" if p["ai"] < peak_tflops * 1e3 / peak_gbps else "compute"
        print(f"{p['label']:40s} AI {p['ai']:8.3f}  {p['gflops']:9.1f} GFLOP/s  {p['gbps']:7.1f} GB/s  ({bound}-bound region)")


if __name__ == "__main__":
    main()
