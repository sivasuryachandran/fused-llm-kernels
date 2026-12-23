"""Step 0 of the performance model: measure this GPU's bandwidth and launch overhead.

    python bench/machine_numbers.py            # writes results/machine_numbers.json

copy_gbps    1 GiB device-to-device copy (reads and writes every byte once), median of 20 timed runs
t_launch_us  a kernel with an empty body, launched <<<1, 1>>> and timed exactly like every benchmark
             (CUDA events around one launch, median of 1,000): the fixed cost each launch adds to a measurement
peak         RTX 4090 spec fp32 (82.6 TFLOP/s), not measured: no kernel in the model uses tensor cores
"""
import json
import os
import statistics
import sys

import torch
from torch.utils.cpp_extension import load_inline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import gpu_specs  # noqa: E402

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void empty_kernel() {}
void launch_empty() { empty_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(); }
"""


def events_median(fn, reps, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts), ts


def main():
    name = torch.cuda.get_device_name()
    n_bytes = 1 << 30
    a = torch.empty(n_bytes // 4, device="cuda")
    b = torch.empty_like(a)
    copy_ms, copy_all = events_median(lambda: b.copy_(a), reps=20, warmup=3)
    del a, b
    copy_gbps = 2 * n_bytes / (copy_ms * 1e-3) / 1e9

    ext = load_inline(name="fk_empty_kernel", cpp_sources="void launch_empty();", cuda_sources=CUDA_SRC,
                      functions=["launch_empty"], verbose=False)
    t_ms, t_all = events_median(ext.launch_empty, reps=1000)
    nothing_ms, _ = events_median(lambda: None, reps=1000)  # events with no kernel between them: timer floor

    peak_bw, peak_tf = gpu_specs(name)
    out = dict(gpu=name, torch=torch.__version__, cuda=torch.version.cuda,
               copy_gbps=round(copy_gbps, 1), copy_ms_median=round(copy_ms, 4),
               copy_gbps_min_max=[round(2 * n_bytes / (max(copy_all) * 1e-3) / 1e9, 1),
                                  round(2 * n_bytes / (min(copy_all) * 1e-3) / 1e9, 1)],
               t_launch_us=round(t_ms * 1e3, 2), t_launch_p10_p90_us=[round(sorted(t_all)[100] * 1e3, 2),
                                                                     round(sorted(t_all)[900] * 1e3, 2)],
               event_pair_no_kernel_us=round(nothing_ms * 1e3, 2),
               peak_fp32_tflops=peak_tf, peak_gbps_spec=peak_bw,
               peak_note="RTX 4090 spec fp32: 16,384 cores x 2 FLOP/FMA x 2.52 GHz. No modelled kernel uses tensor cores.")
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/machine_numbers.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    main()
