| Kernel | Size | Warm time ours / PyTorch (µs) | Cold time ours / PyTorch (µs) | Warm speedup | Cold speedup | GB/s cold (ours) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| add_rmsnorm (ours_fused vs torch_unfused) | 1024x2048 | 21.5 / 104.5 | 44.0 / 61.4 | 4.86× | 1.40× | 762 |
| add_rmsnorm (ours_fused vs torch_unfused) | 2048x2048 | 27.6 / 107.9 | 79.9 / 104.4 | 3.90× | 1.31× | 840 |
| add_rmsnorm (ours_fused vs torch_unfused) | 4096x2048 | 154.6 / 207.6 | 151.8 / 197.8 | 1.34× | 1.30× | 884 |
| add_rmsnorm (ours_fused vs torch_unfused) | 8192x2048 | 305.2 / 692.2 | 299.8 / 678.6 | 2.27× | 2.26× | 895 |
| add_rmsnorm (ours_fused vs torch_unfused) | 16384x2048 | 599.1 / 1466.4 | 591.9 / 1452.0 | 2.45× | 2.45× | 907 |
| softmax (ours_online vs torch_softmax) | 1024x2048 | 21.4 / 22.3 | 23.6 / 23.6 | 1.04× | 1.00× | 712 |
| softmax (ours_online vs torch_softmax) | 2048x2048 | 20.7 / 31.7 | 44.0 / 43.0 | 1.53× | 0.98× | 762 |
| softmax (ours_online vs torch_softmax) | 4096x2048 | 29.7 / 52.2 | 79.7 / 77.8 | 1.76× | 0.98× | 842 |
| softmax (ours_online vs torch_softmax) | 8192x2048 | 153.6 / 152.6 | 154.4 / 155.6 | 0.99× | 1.01× | 869 |
| softmax (ours_online vs torch_softmax) | 16384x2048 | 301.1 / 299.0 | 298.0 / 305.2 | 0.99× | 1.02× | 901 |
| attention (ours_v2 vs torch_sdpa) | qwen2.5-0.5b BH14 N128 D64 causal | 60.4 / 217.5 | 75.0 / 51.9 | 3.60× | 0.69× | 24 |
| attention (ours_v2 vs torch_sdpa) | qwen2.5-0.5b BH14 N512 D64 causal | 201.9 / 233.5 | 273.4 / 133.1 | 1.16× | 0.49× | 27 |
| attention (ours_v2 vs torch_sdpa) | qwen2.5-0.5b BH14 N1024 D64 causal | 385.5 / 698.3 | 512.0 / 622.6 | 1.81× | 1.22× | 29 |
| attention (ours_v2 vs torch_sdpa) | qwen2.5-0.5b BH14 N2048 D64 causal | 788.1 / 2639.0 | 1010.7 / 2593.8 | 3.35× | 2.57× | 29 |
| attention (ours_v2 vs torch_sdpa) | qwen2.5-0.5b BH14 N4096 D64 causal | 2366.5 / 11315.2 | 3008.1 / 11312.1 | 4.78× | 3.76× | 20 |
| attention (ours_v2 vs torch_sdpa) | tinyllama-1.1b BH32 N128 D64 causal | 62.2 / 221.3 | 80.9 / 56.4 | 3.56× | 0.70× | 52 |
| attention (ours_v2 vs torch_sdpa) | tinyllama-1.1b BH32 N512 D64 causal | 210.4 / 331.1 | 284.2 / 268.3 | 1.57× | 0.94× | 59 |
| attention (ours_v2 vs torch_sdpa) | tinyllama-1.1b BH32 N1024 D64 causal | 423.8 / 1514.4 | 541.6 / 1472.7 | 3.57× | 2.72× | 62 |
| attention (ours_v2 vs torch_sdpa) | tinyllama-1.1b BH32 N2048 D64 causal | 1363.9 / 5939.1 | 1746.4 / 5929.0 | 4.35× | 3.39× | 38 |
| attention (ours_v2 vs torch_sdpa) | tinyllama-1.1b BH32 N4096 D64 causal | 5210.6 / 25357.8 | 5222.3 / 25376.8 | 4.87× | 4.86× | 26 |
