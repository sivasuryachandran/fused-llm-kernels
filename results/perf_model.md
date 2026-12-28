# Performance model: predicted vs measured

Predicted = max(DRAM bytes / measured copy bandwidth, FLOPs / fp32 peak) + launch overhead, per launch, written before any measurement (`results/predictions.csv`, committed first). Measured = median CUDA-event time, warm L2 and cold L2 (256 MB write flush). Ratios > 1 mean slower than predicted. Rows where warm or cold is more than 20% off are marked ⚠; each is explained below.

| Kernel | Size | Predicted (µs) | Measured warm (µs) | Measured cold (µs) | Measured/predicted (warm / cold) | Limiter | Nsight DRAM bytes vs counted |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| add_rmsnorm ours_fused | 1024x2048 | 55.1 | 26.1 | 43.0 | 0.47 / 0.78 ⚠ | memory | – |
| add_rmsnorm torch_unfused | 1024x2048 | 82.7 | 75.7 | 61.4 | 0.92 / 0.74 ⚠ | memory | – |
| add_rmsnorm ours_fused | 2048x2048 | 91.8 | 26.5 | 80.8 | 0.29 / 0.88 ⚠ | memory | – |
| add_rmsnorm torch_unfused | 2048x2048 | 128.6 | 101.4 | 105.5 | 0.79 / 0.82 ⚠ | memory | – |
| add_rmsnorm ours_fused | 4096x2048 | 165.1 | 159.7 | 152.6 | 0.97 / 0.92 | memory | – |
| add_rmsnorm torch_unfused | 4096x2048 | 220.2 | 206.3 | 198.7 | 0.94 / 0.90 | memory | – |
| add_rmsnorm ours_fused | 8192x2048 | 311.7 | 303.1 | 300.0 | 0.97 / 0.96 | memory | – |
| add_rmsnorm torch_unfused | 8192x2048 | 403.4 | 690.0 | 682.0 | 1.71 / 1.69 ⚠ | memory | – |
| add_rmsnorm ours_fused | 16384x2048 | 604.9 | 594.5 | 591.9 | 0.98 / 0.98 | memory | -8.5% |
| add_rmsnorm torch_unfused | 16384x2048 | 770.0 | 1462.2 | 1453.2 | 1.90 / 1.89 ⚠ | memory | +75.4% |
| softmax ours_online | 1024x2048 | 36.8 | 18.2 | 24.6 | 0.50 / 0.67 ⚠ | memory | – |
| softmax ours_online | 2048x2048 | 55.1 | 19.5 | 44.2 | 0.35 / 0.80 ⚠ | memory | – |
| softmax ours_online | 4096x2048 | 91.8 | 30.2 | 82.7 | 0.33 / 0.90 ⚠ | memory | – |
| softmax ours_online | 8192x2048 | 165.1 | 160.2 | 151.6 | 0.97 / 0.92 | memory | – |
| softmax ours_online | 16384x2048 | 311.7 | 301.1 | 298.0 | 0.97 / 0.96 | memory | -17.0% |
| attention ours_v2 | qwen2.5-0.5b BH14 N128 D64 causal | 20.5 | 61.3 | 77.8 | 3.00 / 3.80 ⚠ | memory | – |
| attention ours_v2 | qwen2.5-0.5b BH14 N512 D64 causal | 26.5 | 203.8 | 274.4 | 7.70 / 10.36 ⚠ | memory | – |
| attention ours_v2 | qwen2.5-0.5b BH14 N1024 D64 causal | 41.8 | 385.1 | 507.0 | 9.21 / 12.13 ⚠ | compute | – |
| attention ours_v2 | qwen2.5-0.5b BH14 N2048 D64 causal | 111.7 | 788.4 | 1011.7 | 7.06 / 9.06 ⚠ | compute | – |
| attention ours_v2 | qwen2.5-0.5b BH14 N4096 D64 causal | 391.3 | 2373.1 | 2998.3 | 6.06 / 7.66 ⚠ | compute | – |
| attention ours_v2 | tinyllama-1.1b BH32 N128 D64 causal | 23.0 | 61.4 | 81.9 | 2.67 / 3.56 ⚠ | memory | – |
| attention ours_v2 | tinyllama-1.1b BH32 N512 D64 causal | 36.8 | 208.9 | 284.7 | 5.68 / 7.74 ⚠ | memory | – |
| attention ours_v2 | tinyllama-1.1b BH32 N1024 D64 causal | 71.8 | 422.9 | 542.7 | 5.89 / 7.56 ⚠ | compute | – |
| attention ours_v2 | tinyllama-1.1b BH32 N2048 D64 causal | 231.6 | 1370.1 | 1741.8 | 5.91 / 7.52 ⚠ | compute | -22.5% |
| attention ours_v2 | tinyllama-1.1b BH32 N4096 D64 causal | 870.7 | 5214.7 | 5232.6 | 5.99 / 6.01 ⚠ | compute | – |

## Setup

- GPU: Vast.ai RTX 4090 KVM VM, driver 580.95, CUDA 12.4, PyTorch 2.6.0+cu124 (the README's main benchmark ran on a
  different 4090 with PyTorch 2.14, so the PyTorch baseline times here are not comparable with it; ours are).
- Machine numbers (`results/machine_numbers.json`, measured before the predictions): 1 GiB copy 915.5 GB/s (median
  of 20), empty-kernel launch 18.46 µs (CUDA events around one launch, median of 1,000; an event pair with no
  kernel between already costs 8.2 µs on this VM). Peak: RTX 4090 spec fp32, 82.6 TFLOP/s, for every row; no
  modelled kernel uses tensor cores.
- Predictions committed in `b4a72c3` before any benchmark ran; not changed afterwards.

## Nsight byte check (one size per kernel, cold caches)

| Kernel | Size | DRAM read: Nsight / counted | DRAM write: Nsight / counted | Total vs counted |
| --- | --- | ---: | ---: | ---: |
| add+RMSNorm fused (ours) | 16384×2048 | 268.45 / 268.44 MB | 223.0 / 268.4 MB | −8.5% |
| add+RMSNorm unfused (PyTorch 2.6) | 16384×2048 | 805.7 / 402.7 MB | 371.7 / 268.4 MB | +75.4% |
| online softmax (ours) | 16384×2048 | 134.24 / 134.22 MB | 88.5 / 134.2 MB | −17.0% |
| attention v2 (ours) | BH32 N2048 | 50.43 / 50.33 MB | 1.5 / 16.8 MB | −22.5% |

- Reads match to within 0.2% for all three of our kernels. That confirms the counted assumptions: the second pass of
  RMSNorm and softmax re-reads its own row from cache, and attention's K/V re-reads by later query blocks hit L2
  (prediction made before measuring). The L2 traffic shows the re-reads do happen: attention's SMs requested 368 MB
  from L2 (90.3% L2 hit rate) for 50 MB of DRAM reads.
- Writes come in short because the L2 is write-back: part of each kernel's output is still in L2 when the kernel
  ends, so it is written to DRAM later and not counted against the kernel. Over a run of back-to-back calls those
  bytes are still paid, by the next kernel.
- The unfused path is where the count was wrong: the measured path (`x + r`, then `F.rms_norm` in PyTorch 2.6) runs 7
  kernels (Nsight: 6 elementwise kernels and 1 reduction; most likely add, pow, mean, add eps, rsqrt, mul, mul,
  inferred from the kernel types), not the 2 the model assumed, and moves 1,177 MB instead of 671 MB.

## Why the rows marked ⚠ are off

**Small RMSNorm / softmax sizes, warm (1K–4K tokens; ratios 0.29–0.50).** The data fits in the 72 MB L2, so warm
runs read from cache, not DRAM. Evidence: the fused add+RMSNorm costs 26.1 µs at 1K and 26.5 µs at 2K tokens
(twice the data, same time), and Nsight shows 0 bytes of DRAM reads for a warm 1K call (`logs/vm_nsight_run/15_flushprobe.log`).
The limit appears where the footprint passes L2: softmax 4K (32 MB in + 32 MB out) is still warm-fast, 8K is not.

**Small sizes, cold (1K tokens: fused 0.78, unfused 0.74, softmax 0.67).** Two things the model doesn't capture.
(1) Output writes are absorbed by L2: for a cold 1K add+RMSNorm, Nsight measures 16.8 MB of DRAM reads (exactly as
counted) but only 8.9 MB of DRAM writes, which is less than the 16.8 MB of outputs. (2) The 18.46 µs launch cost
is too high when kernels are queued back to back: the unfused path launches 7 kernels, which the model would
charge 129 µs of launch overhead alone, yet the whole cold call takes 61.4 µs. Launch overhead overlaps with the
previous kernel's execution, so it doesn't add once per kernel. The unfused path at 2K tokens (0.79 warm / 0.82 cold) is off for the same
two reasons: its 16 MB intermediates stay in L2 between its 7 kernels, and their launches overlap.

**Unfused PyTorch at 8K and 16K tokens (ratios 1.69–1.90).** The model assumed 2 kernels; PyTorch 2.6 runs 7.
Nsight measured 1,177 MB of DRAM traffic at 16K tokens, 75% more than counted; 1,177 MB at 915.5 GB/s is
1,286 µs, close to the measured 1,453 µs (cold). At 4K tokens the extra passes fit in L2 (each intermediate is
32 MB), which is why the same wrong model happens to land within 10% there.

**Attention v2, every size (ratios 2.7–12).** The model assumes the kernel can run its FMAs at the fp32 peak.
It can't: Nsight (BH32, N2048) classifies it as latency-bound, with compute and memory throughput both at 26.8% of
peak and DRAM at 2.6%. The evidence:
- 239 registers per thread limit each SM to 4 blocks of 2 warps (`launch__occupancy_limit_registers` = 4), so at
  most 8 of 48 warp slots are used: 16.7% theoretical occupancy, 13.5% achieved.
- With so few warps, each scheduler has 0.34 eligible warps per cycle and issues an instruction on only 29.9% of
  cycles; the FMA pipe is busy 18.5% of the time. Top stall reasons: long scoreboard (2.07 cycles per instruction,
  waiting for global-memory loads of Q and of each K/V tile) and wait (1.50, fixed-latency dependencies).
- Every FMA reads one operand from shared memory (`Ks[r][d]`, `Vs[r][d]`): 135 M shared-memory load wavefronts,
  instruction work that the FLOP count doesn't include. exp per score runs on the special-function unit and is
  counted as 1 FLOP, which understates it (guess at its share; not measured separately).
- Small N is worse still (ratios up to 12 at N=1024 for Qwen) because the grid is small: N=128 launches 2 query
  blocks per head, 28 blocks (Qwen) or 64 (TinyLlama) for 128 SMs, each with just 2 warps, so most of the GPU idles.
- Cold is about 25% slower than warm at N ≤ 2048 even though the extra DRAM traffic is ≤ 67 MB (≤ 73 µs at the
  measured bandwidth, against ~370 µs of slowdown at N2048). Guess: at 13.5% occupancy the kernel can't hide the
  longer latency of DRAM misses on the first pass over K/V, so each miss stalls the few warps that exist. At N=4096
  the data no longer fits in L2, warm is already effectively cold, and the two match (5,215 vs 5,233 µs).

## Which predictions held

Within 15% on both warm and cold: fused add+RMSNorm at 4K, 8K and 16K tokens (0.92–0.98); online softmax at 8K and
16K (0.92–0.97); and, by luck of L2, the unfused path at 4K. These are the cases the model describes: large,
memory-bound, one launch, data not in cache. Wrong: anything that fits in L2, the unfused PyTorch path (wrong
kernel count), and attention (it is limited by occupancy and latency, not by either roof).

## Cold-mode caveat

The cold timings use the specified write flush (`zero_()` of 256 MB). Nsight shows it does evict our data, but it
also leaves dirty lines that our kernel then writes back: for a 1K add+RMSNorm, 8.9 MB of DRAM writes and 28.8 µs
after a write flush versus ~0 MB and 21.8 µs after a read flush, with identical 16.8 MB of reads in both. So at
small sizes the write-flush cold time includes about 7 µs that isn't the kernel's own traffic. The read-flush
times are in `results/measured_for_model.csv` (`cold_readflush_us`).
