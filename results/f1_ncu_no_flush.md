# F1: PyTorch's unfused add + RMSNorm without Nsight's per-kernel cache flush

GPU: NVIDIA GeForce RTX 4090 | torch 2.6.0+cu124 (CUDA 12.4) | date 2026-12-28

Whole op profiled once, starting cold (256 MB write flush in the same process just before it). `none` keeps L2 contents between the op's kernels; `all` (Nsight's default, what G4 used) flushes L2 before every kernel. x and r are 33.5 MB each, so reading them once is 67.1 MB.

| Op | Nsight cache control | Kernels | DRAM read (MB) | DRAM write (MB) | L2 read requests (MB) | Kernel time sum (µs) | DRAM read per kernel (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| torch_unfused | none | 7 | 67.5 | 82.2 | 203.1 | 179.7 | 67.1 | 0.2 | 0.1 | 0.0 | 0.0 | 0.1 | 0.0 |
| torch_unfused | all | 7 | 201.5 | 9.8 | 203.4 | 236.8 | 67.1 | 33.6 | 33.6 | 0.0 | 0.0 | 33.6 | 33.6 |
| ours_fused | none | 1 | 67.1 | 58.6 | 76.6 | 137.6 | 67.1 |
| ours_fused | all | 1 | 67.1 | 21.3 | 76.5 | 96.5 | 67.1 |
