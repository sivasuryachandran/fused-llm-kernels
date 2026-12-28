| Kernel | Size | Warm time ours / PyTorch (µs) | Cold time ours / PyTorch (µs) | Warm speedup | Cold speedup | GB/s cold (ours) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| add_rmsnorm (ours_fused vs torch_unfused) | 1024x2048 | 23.6 / 92.6 | 43.0 / 63.5 | 3.93× | 1.48× | 780 |
| add_rmsnorm (ours_fused vs torch_unfused) | 2048x2048 | 27.6 / 105.5 | 79.8 / 105.5 | 3.81× | 1.32× | 841 |
| add_rmsnorm (ours_fused vs torch_unfused) | 4096x2048 | 151.5 / 201.7 | 149.5 / 196.6 | 1.33× | 1.32× | 898 |
| add_rmsnorm (ours_fused vs torch_unfused) | 8192x2048 | 296.9 / 672.8 | 290.8 / 663.6 | 2.27× | 2.28× | 923 |
| add_rmsnorm (ours_fused vs torch_unfused) | 16384x2048 | 580.6 / 1427.4 | 577.5 / 1418.2 | 2.46× | 2.46× | 930 |
| softmax (ours_online vs torch_softmax) | 1024x2048 | 22.5 / 23.6 | 24.6 / 23.6 | 1.05× | 0.96× | 683 |
| softmax (ours_online vs torch_softmax) | 2048x2048 | 23.5 / 33.9 | 42.0 / 42.0 | 1.44× | 1.00× | 799 |
| softmax (ours_online vs torch_softmax) | 4096x2048 | 31.7 / 57.3 | 77.8 / 80.9 | 1.81× | 1.04× | 862 |
| softmax (ours_online vs torch_softmax) | 8192x2048 | 151.6 / 151.6 | 148.5 / 154.6 | 1.00× | 1.04× | 904 |
| softmax (ours_online vs torch_softmax) | 16384x2048 | 294.8 / 292.7 | 291.8 / 300.0 | 0.99× | 1.03× | 920 |
| attention (ours_v2 vs torch_sdpa) | qwen2.5-0.5b BH14 N128 D64 causal | 65.5 / 226.8 | 77.8 / 54.3 | 3.46× | 0.70× | 24 |
| attention (ours_v2 vs torch_sdpa) | qwen2.5-0.5b BH14 N512 D64 causal | 212.8 / 240.6 | 279.6 / 137.2 | 1.13× | 0.49× | 26 |
| attention (ours_v2 vs torch_sdpa) | qwen2.5-0.5b BH14 N1024 D64 causal | 403.5 / 694.3 | 524.3 / 612.4 | 1.72× | 1.17× | 28 |
| attention (ours_v2 vs torch_sdpa) | qwen2.5-0.5b BH14 N2048 D64 causal | 822.3 / 2604.5 | 1038.3 / 2556.0 | 3.17× | 2.46× | 28 |
| attention (ours_v2 vs torch_sdpa) | qwen2.5-0.5b BH14 N4096 D64 causal | 2496.0 / 11091.4 | 3090.9 / 11090.9 | 4.44× | 3.59× | 19 |
| attention (ours_v2 vs torch_sdpa) | tinyllama-1.1b BH32 N128 D64 causal | 65.5 / 229.4 | 82.8 / 59.4 | 3.50× | 0.72× | 51 |
| attention (ours_v2 vs torch_sdpa) | tinyllama-1.1b BH32 N512 D64 causal | 220.2 / 359.4 | 291.8 / 281.5 | 1.63× | 0.96× | 57 |
| attention (ours_v2 vs torch_sdpa) | tinyllama-1.1b BH32 N1024 D64 causal | 445.3 / 1499.1 | 558.1 / 1442.8 | 3.37× | 2.59× | 60 |
| attention (ours_v2 vs torch_sdpa) | tinyllama-1.1b BH32 N2048 D64 causal | 1431.6 / 5853.2 | 1800.7 / 5839.9 | 4.09× | 3.24× | 37 |
| attention (ours_v2 vs torch_sdpa) | tinyllama-1.1b BH32 N4096 D64 causal | 5378.6 / 24813.0 | 5378.0 / 24836.0 | 4.61× | 4.62× | 25 |
