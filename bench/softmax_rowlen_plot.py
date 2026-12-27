"""Plot the softmax row-length sweep against the prediction. Runs anywhere (no GPU): reads results/softmax_rowlen.csv,
writes results/softmax_rowlen.png.

    python bench/softmax_rowlen_plot.py [--csv results/softmax_rowlen.csv] [--out results/softmax_rowlen.png]

The grey band and the dashed line are the prediction committed before the run (results/softmax_rowlen_prediction.md):
a tie up to 8,192 columns, the gap opening between 12,288 and 24,576, and a ceiling of 4/3 from read traffic alone.
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
WARM, COLD = "#2f6b8a", "#c8741e"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/softmax_rowlen.csv")
    ap.add_argument("--out", default="results/softmax_rowlen.png")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv)))
    cols = [int(r["cols"]) for r in rows]

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    ax.axvspan(12288, 24576, color=GRID, alpha=0.6, lw=0)
    ax.text(17000, 1.345, "predicted onset", ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.axhline(1.0, color=MUTED, lw=1)
    ax.axhline(4 / 3, color=MUTED, lw=1, ls="--")
    ax.text(cols[0], 4 / 3 + 0.005, "4/3 ceiling (3 vs 4 units of traffic)", fontsize=8, color=MUTED, va="bottom")
    ax.text(cols[0], 1.0 - 0.005, "tie", fontsize=8, color=MUTED, va="top")
    for mode, color, marker in (("warm", WARM, "o"), ("cold", COLD, "s")):
        y = [float(r[f"ratio_3pass_over_online_{mode}"]) for r in rows]
        ax.plot(cols, y, color=color, lw=2, marker=marker, ms=6, label=f"measured, {mode} L2",
                markeredgecolor="white", markeredgewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(cols)
    ax.set_xticklabels([f"{c // 1024}K" for c in cols], fontsize=8)
    ax.set_xlabel("Row length (columns, fp32)", color=INK)
    ax.set_ylabel("3-pass time ÷ online time", color=INK)
    lo = min(0.9, min(float(r[f"ratio_3pass_over_online_{m}"]) for r in rows for m in ("warm", "cold")) - 0.03)
    hi = max(1.4, max(float(r[f"ratio_3pass_over_online_{m}"]) for r in rows for m in ("warm", "cold")) + 0.03)
    ax.set_ylim(lo, hi)
    ax.set_title("Online vs 3-pass softmax: when does the extra read start to cost?  (above 1 = online faster)",
                 fontsize=10, color=INK, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
