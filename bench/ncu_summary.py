"""One row per Nsight Compute report: what limits each kernel.

Reads every results/*.ncu-rep (written by scripts/ncu_all.sh) through `ncu --import ... --page raw --csv` and
writes results/ncu_summary.csv and results/ncu_summary.md.

    python bench/ncu_summary.py

Columns:
  compute %    sm__throughput: busiest SM unit, as % of its peak ("Compute (SM) Throughput" in the GUI)
  memory %     gpu__compute_memory_throughput: busiest memory unit (DRAM, L2 or L1), as % of its peak
  dram %       DRAM bandwidth alone, as % of peak
  achieved / theoretical occupancy   active warps per SM, measured / allowed by registers and shared memory
  top stalls   the two reasons warps most often waited, in cycles per issued instruction
  bound        Nsight's own rule of thumb: whichever of memory % or compute % is higher and at least 60% is
               the limit. If neither reaches 60%, the kernel is latency-bound: it isn't saturating either one,
               usually because too few warps are ready to hide memory or instruction latency.
"""
import csv
import glob
import io
import os
import re
import subprocess

METRICS = {
    "time_us": "gpu__time_duration.sum",
    "compute_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "memory_pct": "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "achieved_occ_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "theoretical_occ_pct": "sm__maximum_warps_per_active_cycle_pct",
    "regs": "launch__registers_per_thread",
}
# Some ncu versions use a different name for the same metric
ALIASES = {"dram__throughput.avg.pct_of_peak_sustained_elapsed": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"}
STALL = re.compile(r"^smsp__average_warps?_issue_stalled_(.+)_per_issue_active\.ratio$")
TIME_SCALE = {"nsecond": 1e-3, "usecond": 1, "msecond": 1e3, "second": 1e6}


def num(s):
    try:
        return float(str(s).replace(",", ""))
    except ValueError:
        return None


def read_raw(rep):
    out = subprocess.run(["ncu", "--import", rep, "--page", "raw", "--csv"], capture_output=True, text=True,
                         check=True).stdout
    rows = list(csv.reader(io.StringIO(out)))
    start = next(i for i, r in enumerate(rows) if "ID" in r)  # skip any "==PROF==" lines before the header
    header, units, data = rows[start], rows[start + 1], rows[start + 2]
    return {h: (v, u) for h, v, u in zip(header, data, units)}


def bound(mem, comp):
    if mem is None or comp is None:
        return "?"
    if max(mem, comp) < 60:
        return "latency-bound"
    return "memory-bound" if mem >= comp else "compute-bound"


def summarize(rep):
    raw = read_raw(rep)
    row = {"kernel": os.path.splitext(os.path.basename(rep))[0],
           "cuda_kernel": raw.get("Kernel Name", ("?", ""))[0][:60]}
    for key, metric in METRICS.items():
        v, u = raw.get(metric, raw.get(ALIASES.get(metric, ""), (None, "")))
        v = num(v)
        if key == "time_us" and v is not None:
            v *= TIME_SCALE.get(u.strip().lower(), 1)
        row[key] = v
    stalls = sorted(((num(v), STALL.match(k).group(1)) for k, (v, _) in raw.items()
                     if STALL.match(k) and STALL.match(k).group(1) != "selected" and num(v)), reverse=True)
    row["top_stalls"] = "; ".join(f"{name} {v:.1f}" for v, name in stalls[:2])
    row["bound"] = bound(row["memory_pct"], row["compute_pct"])
    return row


def fmt(v, nd=1):
    return "?" if v is None else f"{v:.{nd}f}"


def main():
    reps = sorted(glob.glob("results/*.ncu-rep"))
    if not reps:
        raise SystemExit("no results/*.ncu-rep: run scripts/ncu_all.sh first")
    rows = [summarize(r) for r in reps]
    with open("results/ncu_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    lines = ["| Kernel | Time (µs, base clock) | Compute % | Memory % | DRAM % | Achieved occ. % | Theoretical occ. % "
             "| Top stalls (cycles/instr) | Bound |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['kernel']} | {fmt(r['time_us'])} | {fmt(r['compute_pct'])} | {fmt(r['memory_pct'])} | "
                     f"{fmt(r['dram_pct'])} | {fmt(r['achieved_occ_pct'])} | {fmt(r['theoretical_occ_pct'])} | "
                     f"{r['top_stalls']} | {r['bound']} |")
    open("results/ncu_summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote results/ncu_summary.csv and results/ncu_summary.md")


if __name__ == "__main__":
    main()
