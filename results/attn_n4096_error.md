# Attention accuracy at N = 4,096 against float64 (G10)

GPU: NVIDIA GeForce RTX 4090 | torch 2.6.0+cu124 (CUDA 12.4) | date 2026-12-28

BH 32, D 64, inputs ~ N(0, 1). Reference in float64, computed one head at a time.

| N | Causal | Version | Max abs error | Mean abs error | Bound | Pass |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1024 | True | v1 | 8.88e-07 | 3.28e-08 | 2e-05 | yes |
| 1024 | True | v2 | 9.35e-07 | 3.27e-08 | 2e-05 | yes |
| 1024 | True | v3 | 9.35e-07 | 3.27e-08 | 2e-05 | yes |
| 1024 | False | v1 | 7.44e-07 | 2.92e-08 | 2e-05 | yes |
| 1024 | False | v2 | 6.85e-07 | 2.92e-08 | 2e-05 | yes |
| 1024 | False | v3 | 6.85e-07 | 2.92e-08 | 2e-05 | yes |
| 2048 | True | v1 | 8.65e-07 | 3.05e-08 | 2e-05 | yes |
| 2048 | True | v2 | 8.65e-07 | 3.05e-08 | 2e-05 | yes |
| 2048 | True | v3 | 8.65e-07 | 3.05e-08 | 2e-05 | yes |
| 2048 | False | v1 | 8.20e-07 | 2.79e-08 | 2e-05 | yes |
| 2048 | False | v2 | 7.90e-07 | 2.79e-08 | 2e-05 | yes |
| 2048 | False | v3 | 7.90e-07 | 2.79e-08 | 2e-05 | yes |
| 4096 | True | v1 | 1.00e-06 | 2.92e-08 | 1e-04 | yes |
| 4096 | True | v2 | 1.12e-06 | 2.91e-08 | 1e-04 | yes |
| 4096 | True | v3 | 1.12e-06 | 2.91e-08 | 1e-04 | yes |
| 4096 | False | v1 | 6.26e-07 | 2.74e-08 | 1e-04 | yes |
| 4096 | False | v2 | 6.41e-07 | 2.74e-08 | 1e-04 | yes |
| 4096 | False | v3 | 6.41e-07 | 2.74e-08 | 1e-04 | yes |
