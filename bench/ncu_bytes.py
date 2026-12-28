"""Step 3 of the performance model: check the counted bytes with Nsight Compute, one size per kernel.

    python bench/ncu_bytes.py                  # needs ncu with counter access; writes results/ncu_bytes.csv

ncu's default --cache-control all flushes the caches before each profiled kernel, so DRAM bytes are cold-cache
bytes, the same thing results/predictions.csv counts. Clocks are left unlocked (--clock-control none).
The L2 columns (sectors requested by the SMs, x 32 bytes) show traffic that hit in L2 instead of DRAM: for
attention this is where the K/V re-reads of the tiling should appear.
"""
import csv
import io
import os
import re
import subprocess
import sys

PY = os.environ.get("PYTHON", sys.executable)
METRICS = ["dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_sectors_srcunit_tex_op_read.sum",
           "lts__t_sectors_srcunit_tex_op_write.sum", "gpu__time_duration.sum",
           "sm__warps_active.avg.pct_of_peak_sustained_active", "sm__maximum_warps_per_active_cycle_pct",
           "sm__throughput.avg.pct_of_peak_sustained_elapsed",
           "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"]
SCALE = {"byte": 1, "kbyte": 1e3, "mbyte": 1e6, "gbyte": 1e9, "nsecond": 1e-3, "usecond": 1, "msecond": 1e3,
         "sector": 1, "": 1, "%": 1}
SETUP = re.compile(r"distribution|normal|uniform|fill|rand", re.I)  # input-generation kernels, not the measured path
CASES = [  # kernel, impl, size (as in predictions.csv), profile_one args, kernel regex (None = all but setup kernels)
    ("add_rmsnorm", "ours_fused", "16384x2048", "--kernel add_rmsnorm --rows 16384 --H 2048", "regex:rmsnorm_vec4_kernel"),
    ("add_rmsnorm", "torch_unfused", "16384x2048", "--kernel torch_rmsnorm --rows 16384 --H 2048", None),
    ("softmax", "ours_online", "16384x2048", "--kernel softmax --rows 16384 --H 2048", "regex:online_softmax_kernel"),
    ("attention", "ours_v2", "tinyllama-1.1b BH32 N2048 D64 causal", "--kernel attention --version 2 --BH 32 --N 2048",
     "regex:flash_attn_fwd_v2"),
]


def run(args, regex, metrics=None):
    # metrics=None keeps this script's own list; gaps.py passes other lists for its Nsight items.
    cmd = ["ncu", "--csv", "--clock-control", "none", "--metrics", ",".join(metrics or METRICS)]
    if regex:
        cmd += ["-k", regex, "-c", "1"]
    cmd += [PY, "bench/profile_one.py", *args.split()]
    out = subprocess.run(cmd, capture_output=True, text=True)
    lines = [l for l in out.stdout.splitlines() if l.startswith('"')]
    if not lines:
        raise RuntimeError(out.stdout[-2000:] + out.stderr[-2000:])
    kernels = {}
    for r in csv.DictReader(io.StringIO("\n".join(lines))):
        if regex is None and SETUP.search(r["Kernel Name"]):
            continue
        k = kernels.setdefault(r["ID"], {"name": r["Kernel Name"]})
        v = float(r["Metric Value"].replace(",", "")) * SCALE.get(r["Metric Unit"].strip().lower(), 1)
        k[r["Metric Name"]] = v
    return list(kernels.values())


def main(cases=CASES, out="results/ncu_bytes.csv"):
    """cases/out default to the original 16K-token check; gaps.py (G4) reuses this with the 4K-token cases."""
    preds = {(p["kernel"], p["impl"], p["size"]): p for p in csv.DictReader(open("results/predictions.csv"))}
    rows = []
    for kernel, impl, size, args, regex in cases:
        ks = run(args, regex)
        s = lambda m: sum(k.get(m, 0) for k in ks)
        p = preds[(kernel, impl, size)]
        counted = float(p["dram_bytes_counted"])
        dram = s("dram__bytes_read.sum") + s("dram__bytes_write.sum")
        row = dict(kernel=kernel, impl=impl, size=size, n_kernels=len(ks), kernel_names=" | ".join(k["name"][:50] for k in ks),
                   dram_read_bytes=int(s("dram__bytes_read.sum")), dram_write_bytes=int(s("dram__bytes_write.sum")),
                   dram_bytes=int(dram), counted_bytes=int(counted), dram_vs_counted_pct=round(100 * (dram - counted) / counted, 1),
                   l2_read_bytes_from_sm=int(32 * s("lts__t_sectors_srcunit_tex_op_read.sum")),
                   l2_write_bytes_from_sm=int(32 * s("lts__t_sectors_srcunit_tex_op_write.sum")),
                   ncu_time_us=round(s("gpu__time_duration.sum"), 2),
                   achieved_occupancy_pct=round(max(k.get("sm__warps_active.avg.pct_of_peak_sustained_active", 0) for k in ks), 1),
                   theoretical_occupancy_pct=round(max(k.get("sm__maximum_warps_per_active_cycle_pct", 0) for k in ks), 1),
                   sm_throughput_pct=round(max(k.get("sm__throughput.avg.pct_of_peak_sustained_elapsed", 0) for k in ks), 1),
                   mem_throughput_pct=round(max(k.get("gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed", 0) for k in ks), 1))
        if p.get("bytes_tiling_b"):
            row["counted_tiling_b_bytes"] = int(float(p["bytes_tiling_b"]))
            row["l2_read_vs_tiling_b_pct"] = round(100 * (row["l2_read_bytes_from_sm"] + row["l2_write_bytes_from_sm"]
                                                          - row["counted_tiling_b_bytes"]) / row["counted_tiling_b_bytes"], 1)
        rows.append(row)
        print(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")
    return rows


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    main()
