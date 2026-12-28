# Run-to-run spread (G3)

GPU: NVIDIA GeForce RTX 4090 | torch 2.6.0+cu124 (CUDA 12.4) | date 2026-12-28

The main benchmark (`bench.py --no-cpu`) run 3 times in a row. Each run's `ms` is a median of 100 timed calls (30 for attention); within-run min/max/IQR/std are in `results/bench_spread.csv`.

| Kernel | Impl | Model | Shape | Medians of the runs (µs) | Spread (max − min) / median |
| --- | --- | --- | --- | --- | ---: |
| add_rmsnorm | ours_fused | qwen2.5-0.5b | 1x896 | 23.6 / 23.6 / 24.5 | 3.9% |
| add_rmsnorm | torch_eager | qwen2.5-0.5b | 1x896 | 89.1 / 89.1 / 89.6 | 0.6% |
| add_rmsnorm | ours_fused | qwen2.5-0.5b | 512x896 | 23.4 / 23.6 / 23.6 | 0.7% |
| add_rmsnorm | torch_eager | qwen2.5-0.5b | 512x896 | 89.1 / 89.0 / 90.1 | 1.2% |
| add_rmsnorm | ours_fused | qwen2.5-0.5b | 4096x896 | 25.6 / 25.6 / 25.6 | 0.0% |
| add_rmsnorm | torch_eager | qwen2.5-0.5b | 4096x896 | 90.1 / 90.1 / 91.1 | 1.2% |
| add_rmsnorm | ours_fused | qwen2.5-0.5b | 16384x896 | 259.1 / 259.1 / 259.1 | 0.0% |
| add_rmsnorm | torch_eager | qwen2.5-0.5b | 16384x896 | 567.3 / 567.3 / 567.3 | 0.0% |
| softmax | ours_online | qwen2.5-0.5b | 1792x128 | 21.6 / 22.5 / 22.5 | 4.0% |
| softmax | ours_3pass | qwen2.5-0.5b | 1792x128 | 21.5 / 22.5 / 22.5 | 4.6% |
| softmax | torch_eager | qwen2.5-0.5b | 1792x128 | 22.5 / 23.6 / 23.6 | 4.3% |
| softmax | ours_online | qwen2.5-0.5b | 7168x512 | 31.7 / 31.7 / 30.7 | 3.2% |
| softmax | ours_3pass | qwen2.5-0.5b | 7168x512 | 26.6 / 26.6 / 25.8 | 3.1% |
| softmax | torch_eager | qwen2.5-0.5b | 7168x512 | 23.6 / 23.6 / 23.7 | 0.4% |
| softmax | ours_online | qwen2.5-0.5b | 28672x2048 | 511.0 / 509.1 / 508.9 | 0.4% |
| softmax | ours_3pass | qwen2.5-0.5b | 28672x2048 | 509.9 / 509.9 / 509.1 | 0.2% |
| softmax | torch_eager | qwen2.5-0.5b | 28672x2048 | 505.9 / 506.9 / 506.4 | 0.2% |
| softmax | ours_online | qwen2.5-0.5b | 4096x4096 | 153.6 / 153.6 / 153.6 | 0.0% |
| softmax | ours_3pass | qwen2.5-0.5b | 4096x4096 | 152.4 / 152.6 / 152.6 | 0.1% |
| softmax | torch_eager | qwen2.5-0.5b | 4096x4096 | 149.5 / 149.5 / 149.5 | 0.0% |
| attention | ours_v1 | qwen2.5-0.5b | BH14 N128 D64 causal | 63.5 / 64.5 / 64.5 | 1.6% |
| attention | ours_v2 | qwen2.5-0.5b | BH14 N128 D64 causal | 65.5 / 65.5 / 65.5 | 0.1% |
| attention | ours_v3 | qwen2.5-0.5b | BH14 N128 D64 causal | 72.7 / 72.8 / 72.8 | 0.2% |
| attention | torch_sdpa | qwen2.5-0.5b | BH14 N128 D64 causal | 226.3 / 220.7 / 225.8 | 2.5% |
| attention | unfused_cublas | qwen2.5-0.5b | BH14 N128 D64 causal | 143.4 / 143.3 / 144.0 | 0.5% |
| attention | ours_v1 | qwen2.5-0.5b | BH14 N512 D64 causal | 209.9 / 208.9 / 210.0 | 0.5% |
| attention | ours_v2 | qwen2.5-0.5b | BH14 N512 D64 causal | 212.0 / 212.0 / 213.0 | 0.5% |
| attention | ours_v3 | qwen2.5-0.5b | BH14 N512 D64 causal | 216.1 / 215.9 / 216.5 | 0.3% |
| attention | torch_sdpa | qwen2.5-0.5b | BH14 N512 D64 causal | 237.1 / 234.5 / 235.5 | 1.1% |
| attention | unfused_cublas | qwen2.5-0.5b | BH14 N512 D64 causal | 163.8 / 162.6 / 162.8 | 0.8% |
| attention | ours_v1 | qwen2.5-0.5b | BH14 N1024 D64 causal | 408.6 / 409.4 / 409.6 | 0.2% |
| attention | ours_v2 | qwen2.5-0.5b | BH14 N1024 D64 causal | 402.4 / 402.4 / 403.6 | 0.3% |
| attention | ours_v3 | qwen2.5-0.5b | BH14 N1024 D64 causal | 400.4 / 400.4 / 402.4 | 0.5% |
| attention | torch_sdpa | qwen2.5-0.5b | BH14 N1024 D64 causal | 691.2 / 692.2 / 691.6 | 0.1% |
| attention | unfused_cublas | qwen2.5-0.5b | BH14 N1024 D64 causal | 609.3 / 610.3 / 610.3 | 0.2% |
| attention | ours_v1 | qwen2.5-0.5b | BH14 N2048 D64 causal | 1006.6 / 1006.6 / 1007.6 | 0.1% |
| attention | ours_v2 | qwen2.5-0.5b | BH14 N2048 D64 causal | 816.6 / 820.2 / 820.2 | 0.4% |
| attention | ours_v3 | qwen2.5-0.5b | BH14 N2048 D64 causal | 941.1 / 946.0 / 946.2 | 0.5% |
| attention | torch_sdpa | qwen2.5-0.5b | BH14 N2048 D64 causal | 2601.5 / 2597.6 / 2598.4 | 0.2% |
| attention | unfused_cublas | qwen2.5-0.5b | BH14 N2048 D64 causal | 2686.0 / 2689.0 / 2687.5 | 0.1% |
| attention | ours_v1 | qwen2.5-0.5b | BH14 N4096 D64 causal | 3099.7 / 3115.0 / 3140.5 | 1.3% |
| attention | ours_v2 | qwen2.5-0.5b | BH14 N4096 D64 causal | 2491.4 / 2516.0 / 2497.0 | 1.0% |
| attention | ours_v3 | qwen2.5-0.5b | BH14 N4096 D64 causal | 2823.6 / 2840.5 / 2819.1 | 0.8% |
| attention | torch_sdpa | qwen2.5-0.5b | BH14 N4096 D64 causal | 11073.5 / 11077.6 / 11081.6 | 0.1% |
| attention | unfused_cublas | qwen2.5-0.5b | BH14 N4096 D64 causal | 10692.6 / 10698.2 / 10701.2 | 0.1% |
| add_rmsnorm | ours_fused | tinyllama-1.1b | 1x2048 | 22.6 / 23.6 / 23.6 | 4.1% |
| add_rmsnorm | torch_eager | tinyllama-1.1b | 1x2048 | 89.1 / 88.1 / 89.1 | 1.2% |
| add_rmsnorm | ours_fused | tinyllama-1.1b | 512x2048 | 22.5 / 22.7 / 23.4 | 3.7% |
| add_rmsnorm | torch_eager | tinyllama-1.1b | 512x2048 | 90.1 / 89.1 / 90.6 | 1.7% |
| add_rmsnorm | ours_fused | tinyllama-1.1b | 4096x2048 | 151.5 / 151.5 / 151.5 | 0.0% |
| add_rmsnorm | torch_eager | tinyllama-1.1b | 4096x2048 | 201.8 / 202.6 / 202.7 | 0.4% |
| add_rmsnorm | ours_fused | tinyllama-1.1b | 16384x2048 | 581.6 / 581.6 / 581.6 | 0.0% |
| add_rmsnorm | torch_eager | tinyllama-1.1b | 16384x2048 | 1424.4 / 1425.4 / 1424.4 | 0.1% |
| softmax | ours_online | tinyllama-1.1b | 4096x128 | 22.5 / 22.0 / 22.5 | 2.3% |
| softmax | ours_3pass | tinyllama-1.1b | 4096x128 | 21.6 / 22.5 / 22.5 | 4.3% |
| softmax | torch_eager | tinyllama-1.1b | 4096x128 | 22.5 / 22.7 / 23.6 | 4.8% |
| softmax | ours_online | tinyllama-1.1b | 16384x512 | 56.3 / 57.1 / 56.8 | 1.5% |
| softmax | ours_3pass | tinyllama-1.1b | 16384x512 | 44.0 / 44.9 / 45.1 | 2.3% |
| softmax | torch_eager | tinyllama-1.1b | 16384x512 | 28.7 / 28.7 / 29.7 | 3.6% |
| softmax | ours_online | tinyllama-1.1b | 65536x2048 | 1151.0 / 1151.0 / 1151.0 | 0.0% |
| softmax | ours_3pass | tinyllama-1.1b | 65536x2048 | 1152.0 / 1152.5 / 1153.0 | 0.1% |
| softmax | torch_eager | tinyllama-1.1b | 65536x2048 | 1142.8 / 1142.8 / 1143.8 | 0.1% |
| softmax | ours_online | tinyllama-1.1b | 4096x4096 | 153.6 / 153.6 / 153.6 | 0.0% |
| softmax | ours_3pass | tinyllama-1.1b | 4096x4096 | 152.5 / 152.6 / 152.6 | 0.0% |
| softmax | torch_eager | tinyllama-1.1b | 4096x4096 | 150.5 / 150.5 / 150.5 | 0.0% |
| attention | ours_v1 | tinyllama-1.1b | BH32 N128 D64 causal | 65.5 / 65.5 / 65.5 | 0.0% |
| attention | ours_v2 | tinyllama-1.1b | BH32 N128 D64 causal | 65.5 / 65.7 / 66.6 | 1.6% |
| attention | ours_v3 | tinyllama-1.1b | BH32 N128 D64 causal | 72.7 / 72.8 / 73.6 | 1.3% |
| attention | torch_sdpa | tinyllama-1.1b | BH32 N128 D64 causal | 221.7 / 221.6 / 223.2 | 0.7% |
| attention | unfused_cublas | tinyllama-1.1b | BH32 N128 D64 causal | 148.0 / 144.8 / 147.5 | 2.1% |
| attention | ours_v1 | tinyllama-1.1b | BH32 N512 D64 causal | 221.2 / 222.2 / 222.2 | 0.5% |
| attention | ours_v2 | tinyllama-1.1b | BH32 N512 D64 causal | 219.1 / 220.1 / 220.1 | 0.4% |
| attention | ours_v3 | tinyllama-1.1b | BH32 N512 D64 causal | 216.1 / 216.1 / 217.1 | 0.5% |
| attention | torch_sdpa | tinyllama-1.1b | BH32 N512 D64 causal | 358.4 / 361.5 / 359.4 | 0.9% |
| attention | unfused_cublas | tinyllama-1.1b | BH32 N512 D64 causal | 230.4 / 230.3 / 230.3 | 0.0% |
| attention | ours_v1 | tinyllama-1.1b | BH32 N1024 D64 causal | 578.1 / 576.5 / 579.1 | 0.4% |
| attention | ours_v2 | tinyllama-1.1b | BH32 N1024 D64 causal | 443.4 / 443.4 / 444.3 | 0.2% |
| attention | ours_v3 | tinyllama-1.1b | BH32 N1024 D64 causal | 525.9 / 525.3 / 526.2 | 0.2% |
| attention | torch_sdpa | tinyllama-1.1b | BH32 N1024 D64 causal | 1498.1 / 1499.6 / 1499.6 | 0.1% |
| attention | unfused_cublas | tinyllama-1.1b | BH32 N1024 D64 causal | 1532.9 / 1535.0 / 1534.5 | 0.1% |
| attention | ours_v1 | tinyllama-1.1b | BH32 N2048 D64 causal | 1734.7 / 1737.7 / 1736.7 | 0.2% |
| attention | ours_v2 | tinyllama-1.1b | BH32 N2048 D64 causal | 1442.3 / 1445.3 / 1441.9 | 0.2% |
| attention | ours_v3 | tinyllama-1.1b | BH32 N2048 D64 causal | 1599.5 / 1599.0 / 1601.5 | 0.2% |
| attention | torch_sdpa | tinyllama-1.1b | BH32 N2048 D64 causal | 5851.1 / 5851.7 / 5854.2 | 0.1% |
| attention | unfused_cublas | tinyllama-1.1b | BH32 N2048 D64 causal | 6029.3 / 6033.9 / 6042.5 | 0.2% |
| attention | ours_v1 | tinyllama-1.1b | BH32 N4096 D64 causal | 6488.1 / 6486.0 / 6485.4 | 0.0% |
| attention | ours_v2 | tinyllama-1.1b | BH32 N4096 D64 causal | 5367.8 / 5371.9 / 5372.8 | 0.1% |
| attention | ours_v3 | tinyllama-1.1b | BH32 N4096 D64 causal | 6277.6 / 6279.2 / 6279.8 | 0.0% |
| attention | torch_sdpa | tinyllama-1.1b | BH32 N4096 D64 causal | 24776.2 / 24790.5 / 24793.6 | 0.1% |
| attention | unfused_cublas | tinyllama-1.1b | BH32 N4096 D64 causal | 24075.3 / 24090.1 / 24081.9 | 0.1% |

Largest across-run spread: 4.8%. Rows failing the float64 check: 0.
