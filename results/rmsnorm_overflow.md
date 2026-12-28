# RMSNorm overflow limit (G14)

GPU: NVIDIA GeForce RTX 4090 | torch 2.6.0+cu124 (CUDA 12.4) | date 2026-12-28

fp32 max = 3.403e+38, so h² overflows once |h| > √max = 1.845e+19, and the sum of H = 896 squares once every |h| > √(max / H) = 6.163e+17.

| Case | Kernel | Largest magnitude still correct | First magnitude that fails | What the output becomes |
| --- | --- | ---: | ---: | --- |
| one huge entry | rmsnorm | 1.58e+19 | 2e+19 | all zeros |
| one huge entry | add_rmsnorm (residual = 0) | 1.58e+19 | 2e+19 | all zeros |
| every entry huge | rmsnorm | 5.01e+17 | 6.31e+17 | all zeros |
| every entry huge | add_rmsnorm (residual = 0) | 5.01e+17 | 6.31e+17 | all zeros |

Full sweep (10 magnitudes per decade): `results/rmsnorm_overflow.csv`. The README's Limitations line said "entries above ~1e18".
