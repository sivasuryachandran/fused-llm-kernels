"""Optional: Nsight Compute byte check for the softmax row-length sweep. Needs ncu with counter access (a VM, not a
Docker container; see GPU_RUNBOOK.md). Writes results/ncu_softmax_rowlen.csv.

    python bench/ncu_softmax_rowlen.py

For each row length it profiles one launch of each kernel and reports how many copies of the input were read from
GPU memory (DRAM reads ÷ input bytes). The prediction in results/softmax_rowlen_prediction.md: about 1.0 for both
kernels at short rows, rising toward 2.0 (online) and 3.0 (3-pass) once re-reads stop hitting cache.

ncu's default cache control flushes the caches before each profiled kernel, so these are cold-cache bytes.
The row count matches bench.py's sweep (whole waves, input near 512 MiB).
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ncu_bytes import run  # same ncu invocation and parsing as the performance-model byte check

COLS = (4096, 16384, 32768, 65536, 262144)
EXTRA = ["lts__t_sector_hit_rate.pct", "l1tex__t_sector_hit_rate.pct"]


def resident_rows():
    import torch
    p = torch.cuda.get_device_properties(0)
    return p.multi_processor_count * (p.max_threads_per_multi_processor // 256)


def main():
    import ncu_bytes
    ncu_bytes.METRICS = ncu_bytes.METRICS + EXTRA
    slots, target = resident_rows(), 512 << 20
    rows_out = []
    for cols in COLS:
        rows = max(1, round(target / (slots * cols * 4))) * slots
        n = rows * cols * 4
        for kernel, regex in (("softmax", "regex:online_softmax_kernel"), ("softmax3", "regex:softmax3_kernel")):
            (k,) = run(f"--kernel {kernel} --rows {rows} --H {cols}", regex)
            r = dict(kernel="online" if kernel == "softmax" else "3pass", cols=cols, rows=rows, input_bytes=n,
                     dram_read_bytes=int(k.get("dram__bytes_read.sum", 0)),
                     dram_write_bytes=int(k.get("dram__bytes_write.sum", 0)),
                     input_copies_read=round(k.get("dram__bytes_read.sum", 0) / n, 3),
                     output_copies_written=round(k.get("dram__bytes_write.sum", 0) / n, 3),
                     l2_hit_rate_pct=round(k.get("lts__t_sector_hit_rate.pct", 0), 1),
                     l1_hit_rate_pct=round(k.get("l1tex__t_sector_hit_rate.pct", 0), 1),
                     ncu_time_us=round(k.get("gpu__time_duration.sum", 0), 1),
                     mem_throughput_pct=round(k.get("gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed", 0), 1))
            rows_out.append(r)
            print(r)
    with open("results/ncu_softmax_rowlen.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print("wrote results/ncu_softmax_rowlen.csv")


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    main()
