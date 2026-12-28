# Attention v2 against fp32 peak at the measured clock (G9)

GPU: NVIDIA GeForce RTX 4090 | torch 2.6.0+cu124 (CUDA 12.4) | date 2026-12-28

FP32 lanes: 128 SMs × 128 = 16384. Peak at clock f = lanes × 2 FLOP (one FMA) × f. Spec peak used elsewhere: 82.6 TFLOP/s.

| Shape | Median time (ms) | TFLOP/s | Median SM clock while timing (MHz) | Peak at that clock (TFLOP/s) | % of peak at measured clock | % of spec peak | Memory clock (MHz) | Max temp (°C) | Max power (W) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BH32 N2048 D64 causal | 1.4315 | 12.00 | 2640 | 86.5 | 13.9% | 14.5% | 10501 | 65 | 278 |
| (correctness) | max abs err vs float64 8.67e-07, bound 2e-05 | | | | | | | | |
| BH32 N4096 D64 causal | 5.3568 | 12.83 | 2640 | 86.5 | 14.8% | 15.5% | 10501 | 68 | 311 |
| (correctness) | max abs err vs float64 1.01e-06, bound 0.0001 | | | | | | | | |

## Whole-run clock log (`logs/gaps_run/clocks.csv`, 1155 samples)

| | Min | Median | Max |
| --- | ---: | ---: | ---: |
| SM clock (MHz) | 210 | 345 | 2670 |
| Memory clock (MHz) | 405 | 405 | 10501 |
| Temperature (°C) | 32 | 39 | 68 |
| Power (W) | 13 | 23 | 362 |
