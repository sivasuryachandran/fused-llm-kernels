# Follow-up measurements G1–G21: predictions vs measurements

The predictions are in `results/gap_predictions.md` (commit 5466247) and `results/softmax_rowlen_prediction.md`
(commit 7019858), both committed before any of this ran. They are not edited. This file puts each prediction next
to what was measured, and says plainly where a prediction was wrong.

**Commit hashes.** On 2026-12-27 the repository history was rewritten to change only the commit email to a GitHub noreply address (file contents, messages and dates unchanged), so every commit hash changed. Hashes in this file are the new ones. `results/gap_predictions.md` is left unedited, so it still quotes the old hashes: 4defc07 is now b4a72c3, and 61979e7 is now 7019858.

**Where it ran:** RTX 4090 (128 SMs, 72 MB L2) in a rented Ubuntu 22.04 VM with root access, driver 580.95.05,
CUDA 12.4, PyTorch 2.6.0, Nsight Compute 2024.1.1. All steps and logs: `logs/gaps_run/` (`summary.txt` lists
pass/fail per step). The PyTorch baselines here are PyTorch 2.6, like `cold_vs_warm.csv`. They are **not**
comparable with the README's main table (PyTorch 2.14).

**Correctness:** every timed result was checked against float64. All 466 tests pass, compute-sanitizer reports
0 errors across 52 tool × kernel runs (memcheck, racecheck, synccheck, initcheck), and every item passed its
accuracy check except G1 at its two longest row lengths (below).

**Scorecard (G1–G21):** of 60 predictions (one per table row in that part), **38 held, 20 missed** (4 of them narrowly) and
**2 could not be tested as designed** (G2's backend refusals and G4's L2-reuse hypothesis). Findings that change
a README claim are marked **claim changes**.

---

## G1 — Long-row softmax: online vs 3-pass

Results: `results/softmax_rowlen.md` / `.csv` / `.png`. 512 MiB of input at every row length, whole waves.

| Columns | 2K | 4K | 8K | 12K | 16K | 24K | 32K | 49K | 65K | 98K | 131K | 262K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3-pass ÷ online, cold | 1.00 | 1.00 | 1.00 | 1.04 | 1.06 | 1.18 | 1.26 | 1.29 | 1.31 | 1.30 | 1.29 | 1.30 |

| Prediction | Measured | Verdict |
| --- | --- | --- |
| Tie (0.95–1.05) at 2K–8K columns | 0.994–1.001 | **Held** |
| The gap opens between 12K and 24K columns | 1.04 at 12K, 1.06 at 16K, 1.18 at 24K | **Held** |
| Above 1.10 at 32K | 1.26 | **Held** |
| 1.20–1.33 at 64K and up, never above 1.33 | 1.23–1.31 | **Held** |
| Online bandwidth (counted as one read + one write) 600–700 GB/s when fully spilled | 578–603 GB/s from 24K columns up | **Missed, just** (up to 22 GB/s below the range) |
| Warm ≈ cold within 3% at every size | All within 1.6% except online at 131,072 columns: warm 1,447.9 µs, cold 1,386.0 µs (4.5%) | **Missed at one size** |

**The answer to the interview question:** online softmax starts to beat the 3-pass version at about 12K columns
(3–4%), is 18% faster at 24K and levels off at 1.29–1.31× from 49K columns up, just under the 4/3 ceiling.

**Accuracy gate: failed at 98,304 and 262,144 columns.** Both kernels measured the same error there,
1.1–1.3e-6 max abs against float64, over the 1e-6 bound used everywhere else. It is not an indexing or race bug:
the NumPy port of the same algorithm (`tests/numpy_port.py`) reproduces it (1.04e-6 on 1,536 rows × 98,304
columns), and its row-sum error grows steadily with row length (1.4e-7 at 4K columns, 1.0e-6 at 262K). It is
float32 rounding in **our** long sum, and F3 below shows it is avoidable: PyTorch's GPU softmax stays at
2.3–3.8e-7 on the same row lengths, 2–6× more accurate than ours. Each of our 256 threads adds up N/256 terms
one after another before the block reduction; a sum ordered to keep partial sums small (pairwise, or more
partials per row) would lose less. That is a guess about PyTorch's kernel, not measured.

The bound was not loosened. The timings at those two sizes stand; the accuracy result is reported as a fail.

**Not predicted:** PyTorch's softmax is faster than both our kernels from 8K to 131K columns, by up to 1.56×
(24K columns: 1,129 µs vs 1,758 µs for online). Counted as one read + one write, PyTorch runs at 932–939 GB/s up
to 32K columns, the copy bandwidth of this GPU (938 GB/s): it reads each row from DRAM only once. Its bandwidth
then falls (869 GB/s at 49K, 474 GB/s at 262K), and ours wins only at 262K columns (2,771 vs 3,395 µs).
F4 below measured why: PyTorch reads each row from DRAM once up to 65K columns, our online kernel twice.

## G2 — SDPA backend for fp32

Results: `results/sdpa_backend.md`.

| Prediction | Measured | Verdict |
| --- | --- | --- |
| Default fp32 SDPA runs the memory-efficient backend, one kernel per call | It runs the **MATH backend**: elementwise kernels, a mask fill, `triu`, softmax and two matmuls, at every shape | **Missed** |
| Flash refuses fp32; cuDNN refuses fp32 | Both refuse, and so does the efficient backend | **Not tested as designed** |

PyTorch's own warnings give the reason: "All fused kernels requires query, key and value to be 4 dimensional,
but got Query dim: 3". `bench.py` passes 3-D `[BH, N, D]` tensors, and on PyTorch 2.6 every fused backend refuses
3-D input. So the refusals in this run are about the tensor shape, and say nothing about fp32.

**Claim changes.** On PyTorch 2.6, "SDPA" in this repo means PyTorch's unfused MATH path. Every PyTorch 2.6
comparison against SDPA (`cold_vs_warm.csv`, `cold_vs_warm_v2.csv`: our v2 "3.2–4.6× faster than SDPA" at
N ≥ 2,048) is a comparison against that fallback, not against a fused kernel. The README's main table (PyTorch
2.14, SDPA 0.977 ms at N = 2,048, faster than our v2) clearly ran a fused backend; which one is still unknown.
F2 below reruns SDPA with 4-D inputs: the fused kernel is 1.3–2.6× faster than our v2.

## G3 — Run-to-run spread

Results: `results/bench_spread.md` / `.csv`. The main benchmark three times in a row.

| Prediction | Measured | Verdict |
| --- | --- | --- |
| Shapes above ~100 µs: the three medians agree within ±3% | Largest spread 1.3% | **Held** |
| Shapes under ~20 µs: spread up to ~10% | Largest spread anywhere 4.8% | **Held** |
| Within-run IQR under 5% of the median above ~100 µs | Yes, every row | **Held** |
| No faster/slower conclusion flips above ~100 µs | None flips | **Held** |

## G4 — Nsight at 4K tokens (4,096 × 2,048)

Results: `results/ncu_bytes_4k.csv`.

| | DRAM read | DRAM write | Total | Hand count | Difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fused add + RMSNorm | 67.1 MB | 19.6 MB | 86.7 MB | 134.2 MB | −35% |
| PyTorch unfused (7 kernels) | 201.5 MB | 14.3 MB | 215.8 MB | 167.8 MB | +29% |

| Prediction | Measured | Verdict |
| --- | --- | --- |
| Fused within ±5% of 134.2 MB | 86.7 MB (−35%) | **Missed** |
| PyTorch unfused within ±15% of 167.8 MB | 215.8 MB (+29%) | **Missed** |
| Hypothesis: the unfused path's extra traffic at 4K is L2 traffic, not DRAM | Could not be tested: see below | **Not tested as designed** |

- **Fused:** the reads are exact (67.1 MB = x and r once). The writes come in at 19.6 of 67.1 MB because the
  outputs are still sitting in the write-back L2 when the kernel ends; they reach DRAM later. The README already
  notes the same effect at 16K tokens. A per-kernel Nsight count cannot see writes that land after the kernel.
- **PyTorch:** 201.5 MB of reads is 6 × 33.5 MB: every re-read of the intermediate came from DRAM.
- **Why this doesn't test the hypothesis:** `bench/ncu_bytes.py` runs Nsight with its default
  `--cache-control all`, which **flushes L2 before every profiled kernel**. So no kernel can ever reuse what the
  previous one left in L2, and the measurement cannot show the effect it was meant to look for. That was a flaw
  in how I designed G4. F1 below reruns it without the flush: PyTorch then reads only 67.5 MB from DRAM.

## G5 — Kernels launched by PyTorch's unfused add + RMSNorm

Results: `results/torch_kernel_count.md`.

| Prediction | Measured | Verdict |
| --- | --- | --- |
| PyTorch 2.6: 8 launches in total (7 for `F.rms_norm` + 1 for `x + r`) | **7** in total: 1 for `x + r`, 6 for `F.rms_norm` (pow, mean, add eps, rsqrt, 2 multiplies) | **Missed** |

**Claim changes.** The README and the performance model say "PyTorch's unfused path runs 7 kernels". That is
right for the whole `F.rms_norm(x + r)`, and the earlier "F.rms_norm is 7 kernels" wording is wrong: it is 6.

## G6 — Cold-vs-warm table again, on PyTorch 2.6

Results: `results/cold_vs_warm_v2.md` / `.csv` / `_correctness.csv`. Compared with `results/cold_vs_warm.csv`
(the earlier VM, also PyTorch 2.6).

| Prediction | Measured | Verdict |
| --- | --- | --- |
| Our kernels within ±5% of the earlier times | Cold: every row within ±4.7%. Warm: 11 of 20 rows within ±5%; the misses are small softmax and add + RMSNorm shapes (up to +13.5%) and 5 attention shapes (+5.1–8.5%) | **Missed** for 9 warm rows |
| PyTorch within ±10% (same version) | Every row within ±11.4% (add + RMSNorm 1K rows warm, −11.4%); all others within ±9.8% | **Missed, just**, at one row |
| 4K-token cold fusion speedup close to 1.34× (±0.1) | 1.32× (earlier file: 1.30×) | **Held** |

Attention is 3–5% slower than the earlier VM at every N, warm and cold, so it looks like this GPU runs a little
slower (a guess: a different board or clock). Small warm shapes are 10–30 µs, where a few µs is a large share.

## G7 — The warm-PyTorch anomaly at 1K tokens

Results: `results/warm_anomaly.md` / `.csv`, traces in `logs/gaps_run/`.

| Prediction | Measured | Verdict |
| --- | --- | --- |
| Warm slower than cold in at least 4 of 5 repeats | 5 of 5 (warm 90–92 µs, cold 61 µs) | **Held** |
| Warm with kernels pre-queued behind a spin kernel is faster than cold | 33.8 µs, vs 61.4 µs cold | **Held** |
| Warm timeline: more than 30 µs of idle time between kernels per iteration | 79.2 µs idle in a 108.4 µs span; 29.2 µs of kernel time | **Held** |
| Each kernel's duration is the same or shorter warm than cold | Total 29.2 µs warm vs 57.3 µs cold | **Held** |

**The hypothesis is confirmed:** the warm number measured CPU launch gaps. Warm, the GPU finishes each small
kernel before the CPU has launched the next, so the GPU sits idle for 79 of 108 µs. Cold, the flush kernel gives
the CPU time to queue all 7 launches first. With the gaps removed, warm is 33.8 µs: faster than cold, because the
data is in L2.

**Claim changes.** At small shapes, `bench.py`'s warm PyTorch times include launch gaps, so warm speedups like
"3.9× at 1K tokens" measure PyTorch's launch overhead as much as its kernels. The kernel-only comparison is
33.8 µs (PyTorch, pre-queued) against 23.6 µs (ours, warm), about 1.4×.

## G8 — Attention v2 vs unfused cuBLAS at small N

Results: `results/attn_small_n.csv`, `results/attn_small_n_breakdown.csv`. TinyLlama, BH 32, causal.

| N | 128 | 256 | 512 | 768 | 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v2 speedup over unfused | 3.28× | 1.85× | **1.06×** | 2.56× | 3.47× |
| Unfused softmax kernel (µs) | 3.2 | 6.8 | 22.7 | 153.7 | 292.9 |

| Prediction | Measured | Verdict |
| --- | --- | --- |
| The dip at N = 512 reproduces (below 256 and 768) | 1.06×, against 1.85× and 2.56× | **Held** |
| Hypothesis: at 512 the 33.5 MB score matrix fits in L2; at 768 (75 MB) it doesn't, so the unfused softmax grows much faster than N² from 512 to 768 | The softmax kernel grows 6.8× from 512 to 768, where N² grows 2.25× | **Held** (consistent; L2 hit rates not measured) |
| N = 128/256: launch overhead dominates, speedup reflects kernel counts | The unfused path launches 7 kernels plus a device copy (35 µs of GPU time at N = 128, in a 225 µs measurement) | **Held** |

## G9 — Clocks, and attention v2's % of fp32 peak

Results: `results/attn_peak_at_clock.md`, clock log `logs/gaps_run/clocks.csv`.

| Prediction | Measured | Verdict |
| --- | --- | --- |
| Median SM clock while timing attention: 2,550–2,800 MHz | 2,640 MHz | **Held** |
| No thermal throttling, under 80 °C | Max 68 °C | **Held** |
| % of peak at the measured clock is 0.5–1.5 points below % of spec | 13.9% vs 14.5% (N 2,048), 14.8% vs 15.5% (N 4,096): 0.6–0.7 points | **Held** |

## G10 — Attention accuracy at N = 4,096

Results: `results/attn_n4096_error.md`. Float64 reference computed one head at a time.

| Prediction | Measured | Verdict |
| --- | --- | --- |
| Max abs error at or below 1e-5 at N = 4,096, all versions, causal and not | 6.3e-7 to 1.12e-6 | **Held** |
| Error at 4,096 less than 2× the error at 1,024 | 1.12e-6 vs 9.35e-7 at worst (1.2×) | **Held** |

**Claim changes.** The README's main table says "(fp64 reference skipped above N = 2048)" for N = 4,096. It is
now measured: 1.1e-6.

## G11 — compute-sanitizer with initcheck

Log: `logs/gaps_run/03_g11_sanitize.log`.

| Prediction | Measured | Verdict |
| --- | --- | --- |
| memcheck, racecheck, synccheck and initcheck report 0 errors on every kernel, new variants included | 0 errors in all 52 runs (39 error summaries + 13 racecheck hazard summaries, all zero) | **Held** |

## G12 — Registers, shared memory and spills

Results: `results/registers.txt`, `results/occupancy_theoretical_v2.csv` (ptxas -v, CUDA 12.4, sm_89).

| Prediction | Measured | Verdict |
| --- | --- | --- |
| Existing kernels: same numbers as `occupancy_theoretical.csv` (e.g. v2<64,32> at 217 registers) | v2<64,32> 239, v2<32,32> 154 (was 128), v3<64,32> 239 (was 215), v1<64,64> 158 (was 166). Softmax and RMSNorm unchanged | **Missed** for attention |
| v2<64,64> spills | 245 registers, **0 spills**; limited to 12.5% occupancy by its 32 KB of shared memory | **Missed** |
| v2<64,16>: 150–180 registers, no spills | 188, no spills | **Missed, just** |
| `__expf` variant within ±10 registers of v2<64,32> | 237 vs 239 | **Held** |
| `online_softmax_1exp`: 24–32 registers, 100% occupancy | 24, 100% | **Held** |

The old `occupancy_theoretical.csv` came from a different build; the README's Nsight section already says
"239 registers per thread (this build)", which this run confirms.

## G13 — `expf` vs `__expf` in attention v2

Results: `results/attn_fastexp.csv`.

| Prediction | Measured | Verdict |
| --- | --- | --- |
| At most 5% faster | 0.994–1.001×: no speedup at all | **Held** |
| Accuracy within bounds, max error under 1e-5 | 9.4e-7 to 1.09e-6 | **Held** |

The exponential is not what limits v2. That fits the Nsight verdict (latency-bound by occupancy, not by
arithmetic).

## G14 — RMSNorm overflow limit

Results: `results/rmsnorm_overflow.md` / `.csv`.

| Prediction | Measured | Verdict |
| --- | --- | --- |
| One huge entry: correct up to about 1.8e19 | Correct at 1.58e19, wrong at 2e19 (limit √FLT_MAX = 1.845e19) | **Held** |
| Every entry huge (H = 896): fails at about 6.2e17 | Correct at 5.01e17, wrong at 6.31e17 (limit 6.16e17) | **Held** |
| Past the limit the whole row becomes 0, not inf or NaN | All zeros, both cases | **Held** |
| `rmsnorm` and `add_rmsnorm` behave the same | Same limits | **Held** |

**Claim changes.** Limitations said "entries above ~1e18". Measured: about 6e17 when every entry is that
large (H = 896), up to 1.8e19 for a single large entry, and the failure is a row of zeros, not inf.

## G17 — Causal vs non-causal, D = 32 vs 64 (v2, BH 32)

Results: `results/attn_causal_d.csv`.

| | Causal (ms) | Non-causal (ms) | Non-causal ÷ causal | Key-tile ratio |
| --- | ---: | ---: | ---: | ---: |
| N 2,048, D 64 | 1.502 | 1.731 | **1.15** | 1.94 |
| N 2,048, D 32 | 0.679 | 1.087 | 1.60 | 1.94 |
| N 4,096, D 64 | 5.365 | 8.198 | **1.53** | 1.97 |
| N 4,096, D 32 | 1.942 | 3.133 | 1.61 | 1.97 |

| Prediction | Measured | Verdict |
| --- | --- | --- |
| Non-causal ÷ causal 1.85–2.0 | 1.15–1.61 | **Missed** |
| D = 32 takes 0.4–0.6× the D = 64 time | Causal 0.45 (N 2,048), 0.36 (N 4,096); non-causal 0.63, 0.38 | **Missed** at 3 of 4 |

Causal attention does about half the key-tile work but takes 62–87% of the non-causal time. Non-causal reaches
16.8–21.9 TFLOP/s, causal 11.4–17.7. **A guess, not measured:** causal query blocks have very different amounts
of work (block 0 one tile, the last block N/64 tiles), so in the last wave a few long blocks run while most SMs
sit idle. Nsight per-SM activity would test this; it was not run.

## G18 — v2 tile-size sweep (D 64)

Results: `results/attn_tile_sweep.csv`.

| Bc | Registers | Theoretical occ. | Achieved occ. (N 4,096) | Time N 2,048 / 4,096 (ms) |
| ---: | ---: | ---: | ---: | --- |
| 16 | 188 | 20.8% | 14.1% | 1.546 / 5.600 |
| 32 (default) | 239 | 16.7% | 14.2% | 1.507 / 5.367 |
| 64 | 245 | 12.5% | 11.5% | 2.158 / 7.082 |

| Prediction | Measured | Verdict |
| --- | --- | --- |
| Bc = 64 slowest by more than 10% | 32% (N 4,096) to 43% (N 2,048) slower | **Held** |
| ...because it spills | No spills; its 32 KB of shared memory caps it at 3 blocks per SM | **Missed** (reason) |
| Bc = 16 within ±8% of Bc = 32 | +2.6% and +4.3% | **Held** |
| Achieved occupancy within 3 points of theoretical | Bc 32: 2.5 points, Bc 64: 1.0; Bc 16: 6.7 points | **Missed** for Bc = 16 |

Bc = 16 has the highest theoretical occupancy but no more achieved occupancy than Bc = 32, and it is slower.
The default Bc = 32 is the right choice among the three.

## G19 — Nsight on attention v2 by N (TinyLlama, BH 32, causal)

Results: `results/ncu_attn_by_n.csv`.

| N | Blocks | Waves | Achieved occ. | Eligible warps / scheduler | Issue-slot busy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 64 | 0.12 | 4.7% | 0.13 | 13.2% |
| 512 | 256 | 0.5 | 8.7% | 0.15 | 14.9% |
| 2,048 | 1,024 | 2 | 13.5% | 0.33 | 29.1% |
| 4,096 | 2,048 | 4 | 14.2% | 0.37 | 32.0% |

| Prediction | Measured | Verdict |
| --- | --- | --- |
| N = 128: 64 blocks, under one wave, low occupancy, lowest throughput | 64 blocks, 0.12 waves, 4.7%, lowest | **Held** |
| N ≥ 2,048: achieved occupancy close to the earlier 13.5% | 13.5%, 14.2% | **Held** |
| Eligible warps per scheduler below 1 at every N | 0.13–0.37 | **Held** |
| Issue-slot utilization 30–60% at N ≥ 2,048 | 29.1%, 32.0% | **Missed, just** (0.9 points low at N 2,048) |

## G20 — Online softmax with one exponential per element

Results: `results/softmax_expcount.csv`.

| Prediction | Measured | Verdict |
| --- | --- | --- |
| At 16,384 × 512 the variant closes part of the gap to 3-pass | No: warm 61.4 µs vs 59.4 µs for the original (3% slower); cold identical (76.8 µs). 3-pass: 48.1 warm | **Missed** |
| At 65,536 × 2,048 no change (±2%) | Within 0.1% | **Held** |
| Error at or below 1e-6 | 2.7e-7, 3.4e-7 | **Held** |

The hypothesis that short-row online softmax is limited by its exponential count is wrong: halving the
exponentials in pass 1 changes nothing. Why the 3-pass kernel is faster than online at 512 columns warm
(48.1 vs 59.4 µs) is still open.

## G21 — Splitting v1 → v2 into rescaling and tile size

Results: `results/attn_v1v2_split.csv`. TinyLlama, BH 32, causal; time in ms.

| | v1, Bc 32 | v1, Bc 64 (v1 default) | v2, Bc 32 (v2 default) | v2, Bc 64 |
| --- | ---: | ---: | ---: | ---: |
| N 2,048 | 1.454 | 1.817 | 1.431 | 2.045 |
| N 4,096 | **4.753** | 6.488 | 5.373 | 7.085 |

| Prediction | Measured | Verdict |
| --- | --- | --- |
| Hypothesis: most of v1 → v2's gain is the per-tile rescaling | **Wrong.** At the same tile size, v1 is about as fast as v2 or faster: 1.6% slower at N 2,048 with Bc 32, and 11–12% faster in the other three cases. All the gain comes from the smaller tile | **Missed** |
| At a fixed tile size, v1 ÷ v2 is 1.12–1.25× | 0.88–1.02× | **Missed** |
| Tile size changes time by at most ±8% within one version | 25–43% | **Missed** |
| v2 at Bc 64 slower than v2 at Bc 32 | 1.43× and 1.32× slower | **Held** |

**Claim changes.** The README says "Per-tile rescaling (v2) cut time 16% vs v1". The gain between the two
library defaults is real (16% in the README's run, 21–27% here), but it comes from v2 using Bc = 32 instead of
Bc = 64. The per-tile rescaling
itself does not help, and at N = 4,096 it hurts: **v1 at Bc = 32 is the fastest attention kernel measured here**
(4.75 ms vs v2's 5.37 ms). Registers fit this: v1<64,32> uses 158 registers (20.8% theoretical occupancy),
v2<64,32> uses 239 (16.7%).

---

# Second follow-up (F1–F4): the four questions G1–G21 left open

Predictions: `results/followup2_predictions.md` (commit de2661b, before the run). Script: `bench/followup2.py`.
Ran on a second RTX 4090 VM (same driver 580.95.05, CUDA 12.4, PyTorch 2.6, Nsight 2024.1.1), with Ubuntu's
automatic upgrades switched off first: on the first VM they replaced the NVIDIA driver mid-run. All 466 tests
passed on this VM too. Logs: `logs/followup2/`.

**Scorecard:** 16 predictions, **11 held, 5 missed.**

## F1 — G4 again, without Nsight's per-kernel cache flush

Results: `results/f1_ncu_no_flush.md` / `.csv`. Whole op, profiled once, starting cold (256 MB write flush in the
same process just before it).

| Op, 4,096 × 2,048 | Nsight cache control | DRAM read (MB) | DRAM write (MB) | Kernel time sum (µs) |
| --- | --- | ---: | ---: | ---: |
| PyTorch unfused (7 kernels) | none (L2 kept between kernels) | **67.5** | 82.2 | 179.7 |
| PyTorch unfused (7 kernels) | all (flush before every kernel, as in G4) | 201.5 | 9.8 | 236.8 |
| Ours, fused | none | 67.1 | 58.6 | 137.6 |
| Ours, fused | all | 67.1 | 21.3 | 96.5 |

| Prediction | Measured | Verdict |
| --- | --- | --- |
| PyTorch unfused reads 100–170 MB from DRAM: at least one re-read of h hits L2 | 67.5 MB: x and r once, and **every** re-read hits L2 (the first kernel reads 67.1 MB, the other six 0.0–0.2 MB each) | **Missed** (L2 reuse was even larger than predicted) |
| Fused reads 67 MB ± 5% | 67.1 MB, with and without the flush | **Held** |

**This settles the 4K-token result.** PyTorch's intermediate `h` (33.5 MB) and the other temporaries stay in the
72 MB L2, so its 7 kernels read DRAM only once, as the fused kernel does. Fusing removes no DRAM reads at this
size, which is why the speedup there is 1.32× cold (and 0.97× in the README's PyTorch 2.14 run), not the 2.46×
seen at 16K tokens. The README's explanation ("the intermediate fits in L2 and is re-read from cache") is now
measured, not inferred. The remaining 1.3× under Nsight (179.7 vs 137.6 µs) is the extra L2 traffic and the 7
launches.

## F2 — SDPA with 4-D inputs

Results: `results/f2_sdpa_4d.md` / `.csv`. Same data as `bench.py`, viewed as `[1, BH, N, D]`.

| TinyLlama, BH 32, causal | N 128 | 512 | 1,024 | 2,048 | 4,096 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SDPA, 4-D (ms): `fmha_cutlassF_f32` (memory-efficient backend), 1 kernel | 0.030 | 0.116 | 0.310 | 0.966 | 3.376 |
| SDPA, 3-D (ms): MATH fallback | 0.117 | 0.296 | 1.470 | 5.906 | 25.123 |
| Our v2 (ms) | 0.059 | 0.208 | 0.415 | 1.369 | 5.205 |
| v2 ÷ SDPA 4-D | 1.96 | 1.79 | 1.34 | 1.42 | 1.54 |

| Prediction | Measured | Verdict |
| --- | --- | --- |
| Flash refuses fp32 | Refuses: "Expected query, key and value to all be of dtype: {Half, BFloat16}" | **Held** |
| cuDNN refuses fp32 | Refuses, same reason | **Held** |
| The efficient backend accepts fp32 and runs one CUTLASS kernel | `fmha_cutlassF_f32_aligned_64x64_rf_sm80`, 1 kernel, max error 1.8e-6 | **Held** |
| With 4-D input the default choice is the efficient backend | Yes, at every shape, no warnings | **Held** |
| TinyLlama N 2,048: 0.8–1.3 ms, faster than v2 | 0.966 ms; v2 1.369 ms | **Held** |
| N 4,096: faster than v2 by 1.2–1.6× | 1.54× | **Held** |
| The PyTorch 2.6 "faster than SDPA" results were against the MATH fallback | Yes: with 3-D input SDPA launches 15 kernels (MATH), 3.4–4.8× slower than v2 at N ≥ 2,048 | **Held** |

**Claim changes.** Against PyTorch's fused fp32 attention, our v2 is **1.3–2.6× slower at every N** on this
setup (PyTorch 2.6), in line with the README's PyTorch 2.14 table (0.72× of SDPA). The PyTorch 2.6
"3–4.6× faster than SDPA" numbers in `cold_vs_warm*.csv` measure the fallback, and should not be quoted as
"faster than SDPA". `bench.py` still passes 3-D tensors; on PyTorch 2.14 a fused backend ran anyway (0.977 ms).

## F3 — PyTorch's own fp32 error on long softmax rows

Results: `results/f3_softmax_longrow_error.csv`. Same row counts as G1, inputs 3 × randn, seed 0.

| Columns | 32,768 | 65,536 | 98,304 | 262,144 |
| --- | ---: | ---: | ---: | ---: |
| Ours, online / 3-pass (max abs err) | 7.0e-7 / 7.0e-7 | 6.1e-7 / 6.1e-7 | 7.4e-7 / 7.6e-7 | **1.36e-6** / 1.36e-6 |
| PyTorch fp32 on the GPU | 2.3e-7 | 2.6e-7 | 3.8e-7 | 2.3e-7 |
| Ours ÷ PyTorch | 3.1× | 2.4× | 2.0× | 5.9× |

| Prediction | Measured | Verdict |
| --- | --- | --- |
| PyTorch's GPU softmax is also above 1e-6 at 98K columns and up | 3.8e-7 and 2.3e-7: well under | **Missed** |
| Ours within 3× of PyTorch at every length | 2.0–2.4× at 65K/98K; 3.1× at 32K, 5.9× at 262K | **Missed** at 2 of 4 |

**This corrects G1's explanation.** The error is float32 rounding in our kernels' summation, not an unavoidable
limit of float32: PyTorch's kernel keeps it under 4e-7. With this seed, ours stays under 1e-6 at 98K columns
(7.4e-7; G1's unseeded inputs gave 1.3e-6) but not at 262K (1.36e-6). The bound stays at 1e-6, and the README's
Limitations says our softmax exceeds it on very long rows.

## F4 — Why our softmax slows down on long rows and PyTorch doesn't

Results: `results/f4_ncu_softmax_rowlen.csv`. Copies of the input read from DRAM (Nsight's DRAM read bytes ÷
input size), one launch each, cold.

| Columns | 4K | 16K | 32K | 65K | 262K |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ours, online | 1.00 | 1.69 | 2.00 | 2.00 | 2.00 |
| Ours, 3-pass | 1.00 | 1.67 | 2.85 | 3.00 | 3.00 |
| PyTorch | 1.00 | 1.00 | 1.00 | 1.09 | 2.98 |
| Ours, online: DRAM throughput % of peak | 93.0 | 86.7 | 91.0 | 89.4 | 86.9 |
| PyTorch: L2 hit rate % / achieved occupancy % | 50 / 65 | 63 / 59 | 75 / 61 | 73 / 60 | 26 / 65 |

| Prediction | Measured | Verdict |
| --- | --- | --- |
| Ours read about 1 copy at 4K, rising toward 2 (online) and 3 (3-pass) by 32K | 1.00 at 4K; online 2.00 at 32K; 3-pass 2.85 at 32K, 3.00 from 65K | **Held** |
| PyTorch reads about 1 copy wherever it is faster than our online kernel | 1.00–1.09 from 4K to 65K columns | **Held** |
| Hypothesis: PyTorch keeps the row on-chip (shared memory or registers) between passes | Only at 4K columns (`cunn_SoftMaxForwardSmem`). From 16K up it runs `cunn_SoftMaxForward`, whose re-reads come from L2 (63–75% hit rate) | **Missed** (the mechanism is L2, not on-chip) |
| Our online kernel's DRAM throughput is below 70% at 16K columns and up | 86.7–91.0% | **Missed** |
| The extra copy explains a slowdown of about 1.5× vs short rows | Online 1,140 µs at 4K vs 1,649 µs at 32K: 1.45× | **Held** |

**What this shows.** Our kernels are not slow on long rows; they are at the memory limit, reading the row twice
(online) or three times (3-pass). PyTorch reads it once because its re-reads hit L2. A guess, not measured: our
kernels keep 768 rows in flight (128 SMs × 6 blocks of 256 threads), so the rows being re-read don't fit in L2
past about 12K columns, and PyTorch runs fewer, larger blocks (61% achieved occupancy), which keeps fewer rows in
flight. At 262K columns PyTorch also reads 3 copies and ours wins. Running fewer rows in flight would test this
for our kernels; it was not tried (no new kernel code in this project).
