"""Step 4 of the performance model: predicted vs measured table and plot.

    python bench/perf_report.py      # reads predictions.csv, measured_for_model.csv, ncu_bytes.csv (if present)
                                     # and perf_model_notes.md; writes results/perf_model.md and results/perf_model.png
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(p):
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def main():
    preds = load("results/predictions.csv")
    meas = {(m["kernel"], m["impl"], m["size"]): m for m in load("results/measured_for_model.csv")}
    ncu = {(n["kernel"], n["impl"], n["size"]): n for n in load("results/ncu_bytes.csv")}
    rows = []
    for p in preds:
        k = (p["kernel"], p["impl"], p["size"])
        m, n = meas.get(k), ncu.get(k)
        pr = float(p["predicted_us"])
        r = dict(kernel=p["kernel"], impl=p["impl"], size=p["size"], pred=pr, limiter=p["limiter"],
                 warm=float(m["warm_us"]) if m else None, cold=float(m["cold_us"]) if m else None,
                 ncu=f"{float(n['dram_vs_counted_pct']):+.1f}%" if n else "")
        r["ratio_warm"] = r["warm"] / pr if m else None
        r["ratio_cold"] = r["cold"] / pr if m else None
        rows.append(r)
    f = lambda v, nd=1: "–" if v is None else f"{v:.{nd}f}"
    md = ["# Performance model: predicted vs measured", "",
          "Predicted = max(DRAM bytes / measured copy bandwidth, FLOPs / fp32 peak) + launch overhead, per launch, "
          "written before any measurement (`results/predictions.csv`, committed first). Measured = median CUDA-event "
          "time, warm L2 and cold L2 (256 MB write flush). Ratios > 1 mean slower than predicted. Rows where warm or cold "
          "is more than 20% off are marked ⚠; each is explained below.", "",
          "| Kernel | Size | Predicted (µs) | Measured warm (µs) | Measured cold (µs) | Measured/predicted (warm / cold) "
          "| Limiter | Nsight DRAM bytes vs counted |",
          "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |"]
    for r in rows:
        off = any(x is not None and abs(x - 1) > 0.2 for x in (r["ratio_warm"], r["ratio_cold"]))
        md.append(f"| {r['kernel']} {r['impl']} | {r['size']} | {f(r['pred'])} | {f(r['warm'])} | {f(r['cold'])} | "
                  f"{f(r['ratio_warm'], 2)} / {f(r['ratio_cold'], 2)}{' ⚠' if off else ''} | {r['limiter']} | {r['ncu'] or '–'} |")
    if os.path.exists("results/perf_model_notes.md"):
        md += ["", open("results/perf_model_notes.md").read().strip()]
    open("results/perf_model.md", "w").write("\n".join(md) + "\n")

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    style = {("add_rmsnorm", "ours_fused"): ("#257de0", "o", "add+RMSNorm fused (ours)"),
             ("add_rmsnorm", "torch_unfused"): ("#f47230", "s", "add+RMSNorm unfused (PyTorch)"),
             ("softmax", "ours_online"): ("#00b894", "D", "online softmax (ours)"),
             ("attention", "ours_v2"): ("#6a4ce2", "^", "attention v2 (ours)")}
    pts = [r for r in rows if r["warm"] is not None]
    for key, (c, mk, lab) in style.items():
        sel = [r for r in pts if (r["kernel"], r["impl"]) == key]
        if sel:
            ax.scatter([r["pred"] for r in sel], [r["cold"] for r in sel], c=c, marker=mk, s=46, label=lab + ", cold", zorder=3)
            ax.scatter([r["pred"] for r in sel], [r["warm"] for r in sel], facecolors="none", edgecolors=c, marker=mk, s=46,
                       label=lab + ", warm", zorder=3)
    if pts:
        lo = min(min(r["pred"], r["warm"], r["cold"]) for r in pts) / 1.5
        hi = max(max(r["pred"], r["warm"], r["cold"]) for r in pts) * 1.5
        ax.plot([lo, hi], [lo, hi], color="black", lw=1.2, label="y = x (perfect prediction)")
        ax.fill_between([lo, hi], [lo * 0.8, hi * 0.8], [lo * 1.2, hi * 1.2], color="gray", alpha=0.12, label="±20%")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Predicted time (µs)")
    ax.set_ylabel("Measured time (µs)")
    ax.set_title("Roofline model: predicted vs measured (filled = cold L2, hollow = warm L2)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig("results/perf_model.png", dpi=160)
    print("\n".join(md))
    print("wrote results/perf_model.md and results/perf_model.png")


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    main()
