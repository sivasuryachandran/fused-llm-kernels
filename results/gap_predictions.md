# Predictions for the follow-up measurements (G1–G21)

Written and committed **before** any of these items ran on a GPU (the same practice as commit 4defc07). Not to be
edited after the results come in: where a measurement disagrees, `results/gap_findings.md` says so next to the
prediction.

Numbers referred to as "earlier" come from files already in the repo: `results/bench.csv` (RTX 4090 container,
PyTorch 2.14), `results/cold_vs_warm.csv` and `results/predictions.csv` (RTX 4090 VM, PyTorch 2.6),
`results/occupancy_theoretical.csv`. A **hypothesis** is a guess about *why*, marked as such; the numbers next to it
are what the measurement can confirm or refute.

The GPU for this run is expected to be an RTX 4090 again (128 SMs, 72 MB L2, 1,008 GB/s spec, 82.6 TFLOP/s fp32
spec). If it isn't, the shape of each prediction holds and the absolute numbers don't.

---

## G1 — Long-row softmax: online vs 3-pass

The detailed prediction was committed earlier in `results/softmax_rowlen_prediction.md` (commit 61979e7) and stands
unchanged. In short:

- **2K–8K columns:** a tie, 3-pass ÷ online between 0.95 and 1.05.
- **Gap opens between about 12K and 24K columns.** Each block works on one row, and about 768 rows are in flight
  at once (128 SMs × 6 blocks). The 3-pass kernel's re-reads stop hitting L2 when
  768 rows × 4 B × columns no longer fits in 72 MB (about 23K columns, or about 12K if the output passing through
  L2 is counted too).
- **64K columns and up:** online faster by 1.20–1.33×, never more than 4/3 ≈ 1.33. Past the spill point, 3-pass
  moves 4 row-units of traffic (3 reads + 1 write) and online moves 3.
- **Warm ≈ cold** (within 3%) at every size, because 512 MiB of input never fits in L2.
- The brief for this task put the start of the gap at "~16K–32K columns". Same physics, slightly later; the
  committed 12K–24K range is the one this run is judged against.

## G2 — SDPA backend for fp32

- PyTorch's FlashAttention backend only supports fp16/bf16, so it **refuses fp32**. cuDNN attention also refuses fp32.
- **Prediction:** at every benchmark shape, `F.scaled_dot_product_attention` in fp32 runs the
  **memory-efficient backend** (a CUTLASS `fmha_cutlassF_f32...` kernel), **one kernel per call**.
- The MATH backend runs too (several kernels: matmul, softmax, matmul) but isn't picked by default.
- Earlier, SDPA was 1.33–1.56× faster than our v2 at N ≥ 1,024. A tensor-core-free fp32 CUTLASS kernel being that
  much faster than ours is consistent with this prediction; a fused kernel from a different backend would not change
  the comparison's fairness, since every backend here runs fp32.

## G3 — Run-to-run spread

- **Large shapes (median above ~100 µs):** the three run medians agree within **±3%**.
- **Small shapes (under ~20 µs, e.g. 1-token RMSNorm, 128-column softmax):** spread up to **~10%**, because launch
  overhead and timer resolution are a large share of the time.
- **Within-run IQR:** under 5% of the median for shapes above ~100 µs.
- No median in `bench_spread.csv` moves enough to flip a "faster / slower than PyTorch" conclusion at sizes above
  ~100 µs.

## G4 — Nsight at 4K tokens (4,096 × 2,048)

The hand count in `results/predictions.csv`: fused 134.2 MB, PyTorch unfused 167.8 MB (which assumes the
intermediate `h = x + r` is read twice by the norm but the second read hits L2).

- **Fused add + RMSNorm:** Nsight DRAM bytes within **±5%** of 134.2 MB.
- **PyTorch unfused:** within **±15%** of 167.8 MB. At 4K tokens `h` is 33.5 MB and fits in the 72 MB L2, so its
  re-read comes from L2. This is the brief's prediction: PyTorch's DRAM reads ≈ the hand count, with the
  intermediate re-read coming from L2.
- **Hypothesis this tests:** the fusion gain disappearing at 4K tokens (0.97× earlier) is because the unfused
  path's extra traffic is L2 traffic, not DRAM traffic.

## G5 — Kernel count of PyTorch's unfused add + RMSNorm

- On PyTorch 2.6 (the earlier VM), `F.rms_norm` launched **7 kernels**, plus 1 for `x + r`: **8 in total**.
- **Prediction:** 8 if the installed version is 2.6. If it's a different version, no numeric prediction: the
  count changed between versions before (the 2.14 container's `F.rms_norm` was faster), and this item records it.

## G6 — Cold-vs-warm table on the installed PyTorch version

- **Our kernels:** within **±5%** of the earlier `cold_vs_warm.csv` times at every size (same kernels, same GPU model).
- **PyTorch's times:** within ±10% if the installed version is 2.6; no prediction for a different version.
- **The 4K-token result:** cold fusion speedup stays close to the earlier 1.34× (±0.1) and warm close to the
  earlier warm value.

## G7 — The warm-PyTorch anomaly at 1K tokens (warm 104.5 µs vs cold 61.4 µs)

**Hypothesis:** the warm number includes **CPU launch gaps**. PyTorch's unfused path is about 8 small kernels of a
few µs each. Warm, the GPU finishes each kernel before the CPU has launched the next, so the time between the two
timing events includes idle gaps. Cold, the ~0.3 ms flush kernel ahead of the start event gives the CPU time to
queue every kernel, so the GPU runs them back to back.

Predictions:
- The anomaly **reproduces in at least 4 of 5 repeats** (warm slower than cold).
- **Warm with the kernels pre-queued** behind a spin kernel (`torch.cuda._sleep`, which touches no memory) is
  **faster than cold**, because the data is still in L2 and the launch gaps are gone.
- **The timeline:** in warm mode, idle time between kernels is **more than 30 µs per iteration**. Each kernel's own
  duration is the same or shorter warm than cold.

If the pre-queued warm time is *not* faster than cold, the hypothesis is wrong.

## G8 — Attention v2 vs unfused cuBLAS at small N (TinyLlama, BH 32, causal)

Earlier, v2's speedup over unfused was 1.87× at N = 128, dropped to **1.10× at N = 512**, then rose to 3.75× at
1,024.

- The dip **reproduces**: speedup at 512 below the values at 256 and 768.
- **Hypothesis (a guess):** at N = 512 the unfused path's score matrix (32 × 512 × 512 × 4 B = 33.5 MB) still fits
  in L2, so its softmax and second matmul read the scores from L2, not DRAM. At 768 (75 MB) it no longer fits,
  and at 1,024 (134 MB) the unfused path pays DRAM prices. The per-kernel breakdown should show the unfused
  softmax kernel's time growing much faster than N² between 512 and 768/1,024.
- N = 128 / 256: launch overhead dominates both paths, so the speedup reflects kernel counts (v2: 1, unfused: 4–5).

## G9 — Clocks, and attention v2's % of fp32 peak at the measured clock

- The RTX 4090 boosts above its 2.52 GHz spec clock under load. **Prediction:** median SM clock during the timed
  attention runs between **2,550 and 2,800 MHz**, with no thermal throttling (temperature under 80 °C).
- Earlier, v2 reached 12.6 TFLOP/s (N = 2,048) and 13.2 TFLOP/s (N = 4,096), about **15–16% of the 82.6 spec**.
- **At the measured clock, % of peak is 0.5–1.5 points lower** than % of spec, because the measured clock is above
  the spec clock.

## G10 — Attention accuracy at N = 4,096

- Max abs error vs float64 **at or below 1e-5** for v1, v2 and v3, causal and non-causal. The bound used is
  1e-4, the existing test's bound at N = 4,096.
- **Error grows slowly with N:** the max error at 4,096 is less than 2× the max error at 1,024.
  (Earlier, every N ≤ 2,048 shape stayed at or below 1.5e-6.)

## G11 — compute-sanitizer with initcheck

- **memcheck, racecheck, synccheck and initcheck all report 0 errors** on every kernel, including the new variants.
- No kernel reads global memory it didn't write or receive as input.

## G12 — Registers, shared memory and spills per kernel

- **Existing kernels:** the same numbers as `results/occupancy_theoretical.csv` if the CUDA toolkit is the same
  version. For example, v2<64, 32> uses 217 registers and 16 KB shared memory with 0 spills, at 16.7% theoretical
  occupancy.
- **v2<64, 64>:** **spills**. It needs s[64] + q[64] + o[64] = 192 floats in registers before anything else, and
  the limit is 255.
- **v2<64, 16>:** about 150–180 registers, no spills.
- **The `__expf` variant:** within ±10 registers of v2<64, 32>.
- **`online_softmax_1exp`:** 24–32 registers, the same occupancy as online softmax (100%).

## G13 — expf vs __expf in attention v2

- **Speed:** **at most 5% faster.** Per key and query row, the kernel does 64 FMAs for the score and 64 for the
  output, against one exponential. The exponential is a small share of the work.
- **Accuracy:** still within the 2e-5 bound (1e-4 at N = 4,096). The max error rises but stays under 1e-5. The
  arguments are always ≤ 0 and modest after subtracting the running max, where `__expf`'s error is small.

## G14 — RMSNorm overflow limit

- **One huge entry:** correct up to about **1.8e19** (√ of the fp32 max, 3.4e38). Above that, h² overflows to
  inf, `rsqrtf(inf) = 0`, and the **whole row becomes 0**: silently wrong, **not inf or NaN**.
- **Every entry huge** (H = 896): the sum of 896 squares overflows sooner, at about
  **√(3.4e38 / 896) ≈ 6.2e17**.
- The README's "entries above ~1e18" is roughly this second case. The one-entry limit is about 20× higher.
- `rmsnorm` and `add_rmsnorm` behave identically.

## G17 — Causal vs non-causal, D = 32 vs 64 (v2, BH 32, N 2,048 / 4,096)

- **Non-causal ÷ causal time ≈ 2×**, more precisely **1.85–2.0×**. The brief predicts "≈ 2×". Counting key tiles,
  with 64-row query blocks, the causal kernel loads N(N + 64)/2 keys instead of N², a ratio of 1.94 (N = 2,048)
  and 1.97 (N = 4,096). The last tile of each block is partly masked but still loaded.
- **D = 32 vs D = 64:** half the FLOPs and fewer registers (128 vs 217, so 33% vs 16.7% occupancy). D = 32 takes
  **0.4–0.6×** the D = 64 time.

## G18 — v2 tile-size sweep, Bc = 16 / 32 / 64

- **Bc = 64 is the slowest, by more than 10%**, because it spills registers to local memory (see G12).
- **Bc = 16 is within ±8% of Bc = 32.** It has fewer registers and possibly higher occupancy, but twice as many
  tile loads and `__syncthreads` per key.
- **Achieved occupancy (N = 4,096) tracks theoretical:** within 3 points of the theoretical value for each Bc
  (earlier, v2<64, 32> achieved 13.5% against 16.7% theoretical).

## G19 — Nsight on attention v2 by N (128, 512, 2,048, 4,096)

- **N = 128:** 2 query blocks × 32 heads = **64 blocks** on 128 SMs, so less than one wave (0.125 of a full wave at
  4 blocks per SM). Many SMs idle. Achieved occupancy (per active SM) is low; throughput is lowest of the four.
- **N ≥ 2,048:** 1,024 blocks or more, several waves. Achieved occupancy close to the 13.5% measured earlier.
- **Eligible warps per scheduler stay below 1 at every N.** With about 2 warps per scheduler resident, there is
  rarely a second warp ready to hide latency. This is the "too few warps" diagnosis behind v2's 15% of peak.
- **Issue-slot utilization:** 30–60% at N ≥ 2,048.

## G20 — Online softmax with one exponential per element

Earlier, warm: online 48.1 µs, 3-pass 37.9 µs at 16,384 × 512 (3-pass faster at short rows).

- **16,384 × 512:** the variant **closes part of that gap**. It lands between the online kernel and 3-pass, cold
  and warm. **Hypothesis:** at short rows the work fits in cache and the kernel is limited by instruction count, so
  halving the exponentials in pass 1 matters. This is the brief's prediction too.
- **65,536 × 2,048:** **no change (±2%)**. The kernel is bandwidth-bound at about 90% of peak, so fewer
  instructions don't help.
- Error stays at or below 1e-6.

## G21 — Splitting v1 → v2's 16% into rescaling and tile size

v1 launches with Bc = 64 and v2 with Bc = 32, so the earlier 16% mixes both changes.

- **Hypothesis:** most of the gain is the **rescaling**. v1 rescales the 64-float output after every key: about
  64 extra multiplies per key on top of 128 FMAs, so about a third more arithmetic. v2 does it once per tile.
- **At a fixed tile size, v1 ÷ v2 time is 1.12–1.25×.**
- **Tile-size effect within one version:** at most ±8%.
- **v2 at Bc = 64** is slower than v2 at Bc = 32 (spills, see G12/G18), so v2's default Bc = 32 was the right choice.
