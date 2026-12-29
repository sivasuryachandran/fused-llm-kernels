"""The three figures at the top of the README, drawn only from CSVs already in results/ (no GPU needed).

    python bench/readme_figures.py   # writes results/fig_fusion.png, results/fig_roofline.png, results/fig_perf_model.png

fig_fusion      fused add + RMSNorm speedup vs token count (hidden 2048), with the token count where PyTorch's x + r
                intermediate reaches the 72 MB L2. Sources: results/bench.csv (main run, PyTorch 2.14 eager, warm)
                and results/cold_vs_warm_v2.csv (VM run, PyTorch 2.6 unfused, cold L2).
fig_roofline    Nsight-measured roofline points (results/roofline_points.csv) under the spec roofs.
fig_perf_model  predicted vs measured time (results/predictions.csv, results/measured_for_model.csv), annotated
                with where the model was wrong and the measured reason.
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
BLUE, ORANGE, GREEN, PURPLE, GRAY, INK = "#2a6fdb", "#e8710a", "#12a37f", "#7048e8", "#8a8a8a", "#222222"
L2_BYTES = 72 * 2 ** 20   # RTX 4090 L2
HIDDEN = 2048             # TinyLlama-1.1B
SPEC_BW = 1008e9          # bytes/s
FP32_PEAK = 82.6e12       # FLOP/s


def rows(name):
    return list(csv.DictReader(open(os.path.join(R, name))))


def style(ax):
    ax.grid(True, which="major", color="#e6e6e6", linewidth=0.8)
    ax.grid(True, which="minor", color="#f3f3f3", linewidth=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors="#444444")


def fig_fusion():
    main = sorted((int(r["shape"].split("x")[0]), float(r["speedup_vs_eager"])) for r in rows("bench.csv")
                  if r["kernel"] == "add_rmsnorm" and r["impl"] == "ours_fused" and r["model"] == "tinyllama-1.1b")
    seen, cold = set(), []
    for r in rows("cold_vs_warm_v2.csv"):
        if r["kernel"] == "add_rmsnorm" and r["size"] not in seen:  # the file repeats the first size once
            seen.add(r["size"])
            cold.append((int(r["size"].split("x")[0]), float(r["cold_speedup"])))
    cold.sort()
    l2_tokens = L2_BYTES / (HIDDEN * 4)

    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    style(ax)
    ax.axhline(1, color=GRAY, lw=1, ls=(0, (2, 2)))
    ax.text(1.05, 1.03, "no gain (1×)", color=GRAY, fontsize=8.5, va="bottom")
    ax.axvline(l2_tokens, color=INK, lw=1.1, ls="--")
    ax.text(l2_tokens * 1.06, 3.62, f"x + r = 72 MB = L2 size\n({l2_tokens:,.0f} tokens)", fontsize=8.5, color=INK, va="top")
    ax.plot(*zip(*main), color=BLUE, lw=2, marker="o", ms=7, label="vs PyTorch 2.14 eager, warm (main run)")
    ax.plot(*zip(*cold), color=ORANGE, lw=2, marker="s", ms=7, label="vs PyTorch 2.6 unfused, cold L2 (VM run)")
    for t, s in main:
        ax.annotate(f"{s:.2f}×", (t, s), textcoords="offset points", xytext=(0, -15 if t == 4096 else 8),
                    ha="center", fontsize=8.5, color=BLUE)
    for t, s in cold:
        ax.annotate(f"{s:.2f}×", (t, s), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color=ORANGE)
    ax.annotate("4K tokens: x + r is 32 MB and stays in L2,\nso fusing saves no DRAM traffic (Nsight: both\n"
                "paths read 67.5 MB from DRAM)", xy=(4096, 0.97), xytext=(260, 0.32), fontsize=8.5, color=INK,
                arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.9))
    ax.text(1.0, 2.12, "1–512 tokens: launch overhead dominates;\nfused is 1 launch, eager is 2", fontsize=8.5, color=INK)
    ax.annotate("8K tokens (x + r = 64 MB) already gains, below\nthe 72 MB line: x and r stream through the same\n"
                "L2 and evict it (likely; not measured)", xy=(8192, 2.28), xytext=(40, 2.95), fontsize=8.5, color=INK,
                arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.9))
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 8, 64, 512, 1024, 2048, 4096, 8192, 16384])
    ax.set_xticklabels(["1", "8", "64", "512", "1K", "2K", "4K", "8K", "16K"])
    ax.set_xlim(0.7, 26000)
    ax.set_ylim(0, 3.7)
    ax.set_xlabel("tokens (rows of 2,048 floats)")
    ax.set_ylabel("speedup of fused add + RMSNorm")
    ax.set_title("Fusion only pays once the intermediate leaves the L2 cache (RTX 4090, fp32)", fontsize=11)
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(R, "fig_fusion.png"), dpi=150)


def fig_roofline():
    pts = {r["label"]: r for r in rows("roofline_points.csv")}
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    style(ax)
    ridge = FP32_PEAK / SPEC_BW
    xs = [0.1, ridge, 3000]
    ax.plot(xs, [min(x * SPEC_BW, FP32_PEAK) / 1e9 for x in xs], color=INK, lw=1.6)
    ax.text(0.13, 0.13 * SPEC_BW / 1e9 * 1.35, "DRAM roof 1,008 GB/s (spec)", rotation=33, fontsize=8.5, color=INK)
    ax.text(330, FP32_PEAK / 1e9 * 1.12, "fp32 roof 82.6 TFLOP/s", fontsize=8.5, color=INK, ha="center")
    groups = [("rmsnorm", "RMSNorm", BLUE, "o"), ("add_rmsnorm", "add + RMSNorm", BLUE, "s"),
              ("softmax_online", "online softmax", GREEN, "D"), ("softmax_3pass", "3-pass softmax", GREEN, "^"),
              ("attn_v1", "attention v1", PURPLE, "v"), ("attn_v2_tile_rescale", "attention v2", PURPLE, "P"),
              ("attn_v3_coalesced_qo", "attention v3", PURPLE, "*")]
    for key, lab, c, mk in groups:
        p = pts[key]
        ax.scatter(float(p["ai"]), float(p["gflops"]), color=c, marker=mk, s=70 if mk != "*" else 120,
                   edgecolor="white", linewidth=0.8, zorder=3, label=lab)
    mem = [pts[k] for k in ("rmsnorm", "add_rmsnorm", "softmax_online", "softmax_3pass")]
    bw = [float(p["gbps"]) for p in mem]
    ax.annotate(f"on the memory roof: {min(bw):.0f}–{max(bw):.0f} GB/s\n(91% of spec), DRAM-bound",
                xy=(float(pts["softmax_3pass"]["ai"]), float(pts["softmax_3pass"]["gflops"])), xytext=(0.13, 9000),
                fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.9))
    att = [pts[k] for k in ("attn_v1", "attn_v2_tile_rescale", "attn_v3_coalesced_qo")]
    tf = [float(p["gflops"]) / 1e3 for p in att]
    occ = [float(p["occupancy"]) for p in att]
    ax.annotate(f"attention: {min(tf):.1f}–{max(tf):.1f} TFLOP/s, under both roofs.\nLatency-bound: up to 239 "
                f"registers/thread\n→ {min(occ):.1f}–{max(occ):.1f}% achieved occupancy",
                xy=(float(pts["attn_v2_tile_rescale"]["ai"]), float(pts["attn_v2_tile_rescale"]["gflops"])),
                xytext=(9, 900), fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.9))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 3000)
    ax.set_ylim(40, 2.2e5)
    ax.set_xlabel("arithmetic intensity (FLOP per DRAM byte, Nsight)")
    ax.set_ylabel("achieved GFLOP/s (Nsight)")
    ax.set_title("Measured roofline, RTX 4090 fp32 (Nsight Compute, large shapes)", fontsize=11)
    ax.legend(loc="lower right", fontsize=8, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(R, "fig_roofline.png"), dpi=150)


def fig_perf_model():
    meas = {(m["kernel"], m["impl"], m["size"]): m for m in rows("measured_for_model.csv")}
    groups = {("add_rmsnorm", "ours_fused"): ("add + RMSNorm fused (ours)", BLUE, "o"),
              ("add_rmsnorm", "torch_unfused"): ("add + RMSNorm unfused (PyTorch 2.6)", ORANGE, "s"),
              ("softmax", "ours_online"): ("online softmax (ours)", GREEN, "D"),
              ("attention", "ours_v2"): ("attention v2 (ours)", PURPLE, "^")}
    data = {k: [] for k in groups}
    for p in rows("predictions.csv"):
        k = (p["kernel"], p["impl"])
        m = meas.get((p["kernel"], p["impl"], p["size"]))
        if k in groups and m:
            data[k].append((float(p["predicted_us"]), float(m["cold_us"]), float(m["warm_us"]), p["size"]))
    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    style(ax)
    lo, hi = 12, 9000
    ax.plot([lo, hi], [lo, hi], color=INK, lw=1.2)
    ax.fill_between([lo, hi], [lo * 0.85, hi * 0.85], [lo * 1.15, hi * 1.15], color=GRAY, alpha=0.15, lw=0)
    ax.text(1500, 1500 * 0.62, "y = x, ±15%", fontsize=8.5, color=INK, rotation=38)
    for k, (lab, c, mk) in groups.items():
        d = data[k]
        ax.scatter([x[0] for x in d], [x[1] for x in d], color=c, marker=mk, s=48, zorder=3, label=lab + ", cold L2",
                   edgecolor="white", linewidth=0.6)
        ax.scatter([x[0] for x in d], [x[2] for x in d], facecolor="none", edgecolor=c, marker=mk, s=48, zorder=3,
                   linewidth=1.1, label=lab + ", warm L2")
    att = data[("attention", "ours_v2")]
    r = [x[1] / x[0] for x in att] + [x[2] / x[0] for x in att]
    ax.annotate(f"attention: {min(r):.1f}–{max(r):.0f}× slower than the byte model.\nNot bytes (Nsight reads match "
                "the count to 0.2%):\nlatency-bound at 13.6% occupancy",
                xy=(231.6, 1741.8), xytext=(13.5, 2600), fontsize=8.3, color=INK,
                arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.9))
    un = [x for x in data[("add_rmsnorm", "torch_unfused")] if x[3].startswith(("8192", "16384"))]
    ax.annotate("PyTorch unfused at 8K–16K tokens: 1.7–1.9× slow.\nModel assumed 2 kernels; Nsight found 7,\n"
                "reading 806 MB vs 403 MB counted", xy=(un[-1][0], un[-1][1]), xytext=(1150, 260), fontsize=8.3,
                color=INK, arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.9))
    ax.annotate("small shapes, warm: faster than the DRAM model,\nthe data is already in L2 (not a DRAM read)",
                xy=(55.1, 19.5), xytext=(23, 12.4), fontsize=8.3, color=INK,
                arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.9))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("predicted time, µs (bytes / measured copy bandwidth + launch; written before measuring)")
    ax.set_ylabel("measured time, µs")
    ax.set_title("Byte-count model vs measurement (RTX 4090 VM, PyTorch 2.6)", fontsize=11)
    ax.legend(loc="lower right", fontsize=7.6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(R, "fig_perf_model.png"), dpi=150)


if __name__ == "__main__":
    fig_fusion()
    fig_roofline()
    fig_perf_model()
    print("wrote results/fig_fusion.png, results/fig_roofline.png, results/fig_perf_model.png")
