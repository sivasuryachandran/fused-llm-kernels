# fused-llm-kernels

fp32 CUDA kernels for the memory-bound layers of LLM inference: **fused residual-add + RMSNorm**,
**one-pass online softmax**, and **tiled FlashAttention-style attention** that never stores the N×N score
matrix. Each kernel is tested against float64 references and benchmarked against PyTorch eager, the unfused
cuBLAS path, and a NumPy CPU reference. Shapes come from Qwen2.5-0.5B (hidden 896, 14 heads × 64) and
TinyLlama-1.1B (hidden 2048, 32 heads × 64).

> **Headline (RTX 4090, fp32):** fused add + RMSNorm and online softmax run at **90% of the 1,008 GB/s spec
> DRAM bandwidth** (about 99% of what a plain 1 GiB copy reaches on the same card). Fused add + RMSNorm is
> **1.24× faster than PyTorch eager** at 16,384 tokens. Tiled attention v2 is **16% faster than v1** (a gain
> that comes from its smaller tile, not its per-tile rescaling; see the follow-up below) and **4.7× faster than
> the unfused cuBLAS path** at N = 4,096, and stays **0.72× the speed of PyTorch SDPA**. All tests pass and
> compute-sanitizer is clean. Online softmax beats the 3-pass version by up to **1.31× on rows of 49K columns
> or more**, and ties it below 8K.

## Results at a glance

Three plots, all drawn from CSVs in `results/` by `bench/readme_figures.py`. Every number below is measured on
an RTX 4090 in fp32; the full tables and methods follow in "Results".

**1. Fusion only pays once the intermediate leaves the cache.** Fusing the residual add into RMSNorm saves
writing and re-reading `x + r`. That only saves DRAM traffic once `x + r` stops fitting in the 72 MB L2. At 4K
tokens it is 32 MB, stays in L2, and fusion gains nothing against PyTorch 2.14 (0.97×). At 16K tokens it gains
1.24×. Against PyTorch 2.6's 7-kernel unfused path with a cold L2, the jump comes between 4K (1.32×) and 8K
(2.28×) tokens.

![fused add + RMSNorm speedup vs tokens](results/fig_fusion.png)

**2. Two kernels sit on the memory roof; attention sits under both roofs.** RMSNorm and both softmaxes stream
at 920–922 GB/s (91% of the 1,008 GB/s spec), so there is little left to gain in them. Attention reaches
9.5–11.6 TFLOP/s, 11–14% of the fp32 peak, and is limited by neither bytes nor FLOPs. It is latency-bound: each
thread holds a 64-float query and output row in registers (up to 239 registers per thread), which leaves room
for 10.9–13.6% achieved occupancy.

![measured roofline](results/fig_roofline.png)

**3. The byte-count model, and where it was wrong.** I predicted each kernel's time from counted bytes before
measuring anything (`results/predictions.csv`, committed first). It lands within 15% for the large memory-bound
shapes. It misses in three places, each for a measured reason:
- **Attention:** 2.7–12× slower than predicted. The bytes were right (Nsight DRAM reads match the count within
  0.2%), so the time is lost to latency at low occupancy.
- **PyTorch's unfused path at 8K–16K tokens:** 1.7–1.9× slower than predicted. I assumed 2 kernels; Nsight found
  7, reading 806 MB where I counted 403 MB.
- **Small shapes with a warm cache:** faster than predicted, because the data is already in L2 and never comes
  from DRAM.

![predicted vs measured](results/fig_perf_model.png)

### What surprised me

- **A data race that every test missed.** All 261 tests passed and repeated runs were bit-identical, but
  compute-sanitizer's racecheck found a real race in the block reduction. While warps 1–7 were still reading the
  per-warp partial sums from shared memory, thread 0 could already be overwriting `sm[0]` with the final result.
  The values those warps read were thrown away, so no output was ever wrong. That is exactly why no test could
  see it. The fix is one line in each of the two helpers: only warp 0 reads the partials.
- **I credited a speedup to the wrong change.** Attention v2 was 16% faster than v1, and I attributed it to v2's
  per-tile rescaling. Splitting the two changes showed it came from v2's smaller tile (32 keys instead of 64). At
  the same 32-key tile, v1 is within 2% of v2 at N = 2,048 (1.454 vs 1.431 ms) and 12% faster at N = 4,096 (4.753
  vs 5.373 ms).
- **Fusion did nothing at 4K tokens.** My byte model predicted up to 1.5× for fused add + RMSNorm; at 4,096 tokens
  it measured 0.97×. Nsight showed why: starting from a cold cache, PyTorch's 7 kernels read 67.5 MB from DRAM,
  the same as the fused kernel. Its intermediate never left L2, so there was no traffic left to save.

The same byte-counting applied to FFT convolution is in
["How this applies to FFT convolution"](#how-this-applies-to-fft-convolution).

## Results

Every number comes from a script: `bench/bench.py` writes `results/bench.csv` (112 rows: every kernel, baseline
and shape), and `bench/occupancy.py` writes `results/occupancy_theoretical.csv`. Logs of the whole run are in
`logs/`. Nothing is typed in manually. Median of 100 timed runs (30 for attention) after warm-up, CUDA events.

**Hardware / software:** NVIDIA GeForce RTX 4090 (24 GB, sm_89), driver 610.57.04, CUDA 13.2, PyTorch
2.14.1+cu132, Ubuntu 24.04 in a Vast.ai Docker container. Spec DRAM bandwidth 1,008 GB/s; a 1 GiB
device-to-device copy measured 916 GB/s in this run; fp32 peak 82.6 TFLOP/s. TF32 disabled everywhere.

| Kernel (version) | Shape | Ours (ms) | PyTorch eager (ms) | cuBLAS / unfused (ms) | Achieved BW: % of 1,008 spec / % of 897 measured | Theoretical occupancy | Max error vs fp64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| add + RMSNorm | 16384 × 2048 | 0.590 | 0.733 | n/a | 90.3% / 101.5% | 100% | 1.2e-6 |
| add + RMSNorm | 4096 × 2048 | 0.148 | 0.143 | n/a | 89.7% / 100.8% | 100% | 1.1e-6 |
| online softmax | 65536 × 2048 | 1.174 | 1.196 | n/a | 90.8% / 102.0% | 100% | 3.3e-7 |
| online softmax | 4096 × 4096 | 0.152 | 0.148 | n/a | 87.9% / 98.7% | 100% | 2.1e-7 |
| attention v1 | BH 32, N 2048, causal | 1.610 | 0.977 (SDPA) | 6.093 | n/a | 12.5% | 1.2e-6 |
| attention v2 (tile rescale) | BH 32, N 2048, causal | **1.359** | 0.977 (SDPA) | 6.093 | n/a | 16.7% | 1.2e-6 |
| attention v3 (coalesced Q/O) | BH 32, N 2048, causal | 1.508 | 0.977 (SDPA) | 6.093 | n/a | 12.5% | 1.2e-6 |
| attention v2 | BH 32, N 4096, causal | **5.187** | 3.748 (SDPA) | 24.48 | n/a | 16.7% | 1.1e-6 (follow-up run, G10) |

Two bandwidth columns: "% of 1,008" is against the spec sheet; "% of 897" is against an achievable-bandwidth
figure measured earlier on this card. This run's own copy test reached 916 GB/s, which is why some kernels
exceed 100% of 897: against 916 they are at 97–99%. In short, both memory-bound kernels run at the practical
limit of the card. Occupancy in this table is **theoretical**, computed from the compiler's register and
shared-memory report (`bench/occupancy.py`); measured (achieved) occupancy is in "Nsight Compute" below.

![roofline](results/roofline.png)

The roofline is measured: DRAM bytes, time and fp32 instruction counts all come from Nsight Compute
(`results/ncu_metrics.csv`, normal boost clocks), on a second RTX 4090 (a Vast.ai VM; see "Nsight Compute").
RMSNorm and softmax sit on the bandwidth roof at 920–922 GB/s. Attention sits in the compute region (about 354
FLOP per DRAM byte, because K/V re-reads hit L2) at 10.4 TFLOP/s for v2, 13% of the fp32 peak: under neither
roof, which Nsight attributes to latency and low occupancy.

### What the numbers say

**Fusion pays off only when the intermediate leaves the cache.** At 16,384 × 2,048, fused add + RMSNorm is
1.24× faster than eager (the byte model predicted up to 1.5×). At 4,096 × 2,048 it is 0.97×, a tie: eager's
intermediate `x + r` is only 32 MB, fits in the 4090's 72 MB L2, and is re-read from cache, so fusing saves no
DRAM traffic. Nsight confirmed this in the follow-up (`results/f1_ncu_no_flush.md`): starting cold, PyTorch's 7
kernels read 67.5 MB from DRAM at 4K tokens, exactly x and r once, the same as the fused kernel. At one token (decode) fusion is 1.9× faster for a different reason: the time is launch overhead,
and fused is one launch instead of two.

**Online softmax ties the 3-pass version.** At every DRAM-sized shape both run at ~90% of peak in the same time.
A row of 2,048–4,096 floats is 8–16 KB, so the 3-pass kernel's extra reads of the same row hit L1/L2, not DRAM.
The one-read advantage only matters when a row is too big to stay cached, and the follow-up sweep measured
where that starts (`results/softmax_rowlen.md`): online pulls ahead at about 12K columns and levels off at
1.29–1.31× from 49K columns, just under the 4/3 limit of 3 vs 4 row-sized memory transfers. On those long rows
PyTorch's softmax beats both of ours up to 131K columns; ours wins only at 262K. Nsight shows why
(`results/f4_ncu_softmax_rowlen.csv`): past ~16K columns our kernels read the row from DRAM twice (online) or
three times (3-pass), at 87–93% of peak bandwidth, while PyTorch's re-reads still hit L2 and it reads the row
once. At mid-size shapes that fit in L2
(16,384 × 512) both of ours are slower than PyTorch (0.47–0.60×): with 512 columns, a 256-thread block per row
gives each thread two elements, and the block-wide reductions dominate. PyTorch switches to a different kernel
for short rows; ours doesn't.

**Attention: v2 helped, v3 didn't.** v2 cut time 16% vs v1 at N = 2,048 and 4,096. The follow-up run split that
gain (`results/attn_v1v2_split.csv`): it all comes from v2's smaller tile (Bc = 32 vs v1's 64). At the same tile
size v1 is as fast as v2 or faster, so the per-tile rescaling itself doesn't help; v1 at Bc = 32 was the fastest
kernel in that run (4.75 vs 5.37 ms at N = 4,096). `fk.attention` still uses v2, since v1 at Bc = 32 is not a
library default.
Coalescing the Q loads and O stores (v3) made it 11% slower than v2. Q and O are touched once per row, a
tiny share of the traffic, while v3's extra 16.6 KB of shared memory drops resident blocks per SM from 4 to 3
(theoretical occupancy 16.7% → 12.5%). Nsight confirms the occupancy drop: achieved occupancy 13.5% for v2 and
10.9% for v3, and v3 takes 12% longer under the profiler. So `fk.attention` uses v2. At N ≥ 2,048 every version is 2.9–4.7× faster than the unfused cuBLAS path (v2: 3.5–4.7×), and v2 runs
at 0.72× of SDPA. On PyTorch 2.6 with 4-D inputs, SDPA's fused fp32 kernel (CUTLASS memory-efficient
attention) is 1.3–2.6× faster than v2 at every N (`results/f2_sdpa_4d.md`). All three hold 64-float q and o arrays in registers (166–217 registers per thread in this build, 158–239 with CUDA 12.4), which caps
occupancy at 12.5–16.7%. That is the main limit of the one-thread-per-row design.

**Accuracy.** Every kernel's max error vs float64 is ≤ 1.5e-6, inside every test tolerance (softmax by 3×, attention by 13×).
At the largest shapes our softmax and attention are slightly *more* accurate than PyTorch's (e.g. SDPA 2.6e-6).

**CPU reference.** NumPy on the same data: add + RMSNorm 16,384 × 2,048 takes 68 ms (116× slower);
attention BH 32, N 1,024 takes 310 ms (743× slower than v2).

### Correctness on the GPU

- `pytest`: **261 passed** (216 CUDA tests + 45 NumPy-port tests), unchanged tolerances. With the follow-up
  tests added (kernel variants, attention at N = 4,096, the RMSNorm overflow limit): **466 passed** on the VM.
- `scripts/sanitize.sh`: **24/24 clean** (memcheck, racecheck and synccheck on every kernel, at shapes that hit
  tile edges). With initcheck and the new variants added: **52/52 clean** on the VM. With the accuracy-study variants: **594 passed** and the
  variants **24/24 clean** under all four tools (third VM run, `logs/acc_run/`). After switching `fk.softmax` to
  Kahan: **594 passed** and `scripts/sanitize.sh` **72/72 clean** (`logs/kahan_default/`).
- Racecheck found one real race in the first run, in the block reduction (`blockReduce` in `common.cuh` and
  `blockReduceMS` in `softmax.cu`). Every warp read the per-warp partials while thread 0 could already be
  overwriting `sm[0]` with the final result. The values read by warps 1–7 were thrown away, so outputs were never
  wrong (tests passed and runs were bit-identical), but it was a genuine data race. The fix: only warp 0 reads
  the partials (one line in each helper). Racecheck is now clean.
- Compiler report: no register spills in any kernel.

### Nsight Compute: memory-bound or not

Profiled on a Vast.ai RTX 4090 **VM** (KVM, driver 580.95, CUDA 12.4, PyTorch 2.6), as root; the container used for
the table above blocks the GPU counters (`ERR_NVGPUCTRPERM`). Full reports for all 7 kernels are in the release
tarball (`.ncu-rep`, not in git); `results/ncu_summary.md` is the table below. Large shapes only (RMSNorm
16,384 × 2,048, softmax 65,536 × 2,048, attention BH 32, N 2,048), so the data can't hide in the 72 MB L2. Times
are at the profiler's locked base clock, so they are slower than the benchmark table.

| Kernel | Time (µs) | Compute % | Memory % | DRAM % | Achieved / theoretical occupancy | Top stalls (cycles per instruction) | Verdict |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| RMSNorm | 243.6 | 8.2 | 93.3 | 93.3 | 85.6% / 100% | long scoreboard 98.5, barrier 15.3 | memory-bound |
| add + RMSNorm | 538.5 | 4.3 | 93.3 | 93.3 | 89.6% / 100% | long scoreboard 143.6, barrier 36.7 | memory-bound |
| online softmax | 1122.5 | 25.2 | 93.6 | 93.6 | 89.8% / 100% | long scoreboard 32.0, barrier 4.6 | memory-bound |
| 3-pass softmax | 1126.3 | 17.1 | 93.4 | 93.4 | 89.6% / 100% | long scoreboard 42.4, barrier 13.4 | memory-bound |
| attention v1 | 2300.4 | 23.8 | 23.5 | 2.3 | 11.0% / 12.5% | long scoreboard 1.4, wait 1.1 | latency-bound |
| attention v2 | 2014.6 | 26.8 | 26.8 | 2.6 | 13.5% / 16.7% | long scoreboard 2.1, wait 1.5 | latency-bound |
| attention v3 | 2254.4 | 24.1 | 24.1 | 2.3 | 10.9% / 12.5% | long scoreboard 2.2, wait 1.5 | latency-bound |

Verdict rule (Nsight's own): whichever of memory % or compute % is higher and at least 60% is the limit; below
60% on both means latency-bound.

- **RMSNorm and softmax are memory-bound and at the limit:** DRAM at 93% of peak, compute under 26%, 86–90%
  achieved occupancy. Their warps mostly wait on global loads (long scoreboard), which is what a kernel streaming
  at full DRAM bandwidth should look like. There is little left to gain in these kernels.
- **Attention is latency-bound, not memory- or compute-bound:** both throughputs at ~27%, DRAM at 2.6%.
  239 registers per thread (this build) allow only 4 blocks of 2 warps per SM, so 16.7% theoretical occupancy;
  each scheduler has 0.34 eligible warps per cycle and issues on 30% of cycles. The fix is more warps per SM
  (fewer registers per thread, or several threads per query row), not fewer bytes.
- **Bytes counted vs measured** (`results/ncu_bytes.csv`): DRAM reads match the hand count within 0.2% for
  all three kernels, including attention, whose K/V re-reads (368 MB of L2 requests) hit L2 as predicted. DRAM
  writes come in short because outputs are still in the write-back L2 when the kernel ends.

### Performance model and cold-cache timing

`results/perf_model.md` predicts every kernel's time from its byte and FLOP counts before measuring
(`bench/perf_model.py`, committed before the benchmark ran), then compares against warm and cold-L2 timings.
It holds within 15% for large memory-bound shapes (fused add + RMSNorm ≥ 4K tokens, softmax ≥ 8K) and misses
where the data fits in L2, where PyTorch's unfused path runs 7 kernels instead of the assumed 2, and for attention
(measured 2.7–12× slower than predicted, for the latency reasons above). `bench.py --cold` flushes L2 before
every timed run; `results/cold_vs_warm.md` compares warm and cold (these two runs used PyTorch 2.6, whose
baselines are not comparable with the table above).

![predicted vs measured](results/perf_model.png)

### Long-row softmax accuracy

**Hypothesis.** On long rows our softmax was 2–6× less accurate than PyTorch's (F3). Each of the 256 threads in
a row's block adds its share of the terms one after another in float32: 32 adds at 8K columns, 1,024 at 256K. I
suspected that this serial sum, not the 8-level tree that merges the threads, was where the error came from. The
3-pass kernel has the same serial sum and showed the same error, which fit.

**Method.** I added three variants of the online kernel that change only how each thread sums
(`fk.softmax_variant`). Everything else is shared, so any change in error comes from the sum:
- **Kahan:** a compensated float sum, in the Neumaier form. When the running max grows, the compensation is
  rescaled together with the sum.
- **Pairwise:** chunks of 8, then a binary tree.
- **fp64:** the sum accumulated in a double.

`bench/softmax_accuracy.py` measures 4K–256K columns, 64 rows, 3 input distributions and 5 seeds against a
float64 reference, plus timing (`results/softmax_accuracy.csv`).

Run conditions: RTX 4090 VM, CUDA 12.4, PyTorch 2.6. All 594 tests pass, and compute-sanitizer is clean on every
variant (24/24). No variant spills to local memory; registers per thread are 24 for serial, Kahan and fp64, and
40 for pairwise.

Worst case over 5 seeds at 262,144 columns, inputs 5 · N(0, 1):

| | serial (current) | Kahan | fp64 | pairwise | PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: |
| row-sum error \|Σy − 1\| | 2.06e-6 | 2.41e-7 | 2.41e-7 | 3.23e-7 | 5.78e-7 |
| max absolute error | 1.16e-6 | 2.31e-7 | 2.31e-7 | 2.05e-7 | 3.06e-7 |
| max relative error | 4.10e-6 | 2.28e-6 | 2.28e-6 | 2.38e-6 | 2.63e-6 |
| time (ms, 512 rows) and ratio to serial | 1.848 | 1.848 (1.00×) | 1.859 (1.01×) | 1.851 (1.00×) | 2.270 |

![softmax error vs row length](results/softmax_accuracy.png)

**What it shows.**
- **The hypothesis holds for spread-out inputs.** With 5 · N(0, 1) inputs, serial's row-sum error grows from
  2.9e-7 at 4K columns to 2.06e-6 at 256K. Kahan and fp64 stay between 1.7e-7 and 2.8e-7 at every length: 8.5×
  better than serial at 256K, and 2.4× better than PyTorch there.
- **Kahan and fp64 give identical errors** in all 105 accuracy cases. Once the per-thread sum is exact enough,
  the error left comes from the shared parts: the float tree, the division and `expf`.
- **Relative error has a floor the sum can't fix.** All variants stay at about 2.2e-6, already reached at 4K
  columns. That floor comes from rounding `x − m` before `expf` on the smallest outputs (the prediction written
  into the harness before measuring).
- **On uniform inputs nothing changes.** Every variant sits at about 1.9e-7 row-sum error, and PyTorch at about
  9e-8, 2× better even at 4K columns, where each thread adds only 16 terms. So that gap does not come from the
  per-thread sum. Not investigated; the likely suspects are the output stage or `expf`.
- **No speed cost.** Every variant is within 0.96–1.01× of serial at every length. These long rows are
  memory-bound, so the extra adds (and the fp64 unit) are hidden behind DRAM.

**Default: Kahan.** `fk.softmax` now uses the Kahan sum. It has the same accuracy as fp64, the same 24
registers as serial, and no measured cost. Unlike fp64, it doesn't depend on fp64 throughput, which is only
1/64 of the fp32 rate on GeForce cards: this memory-bound case hides that cost, but a compute-heavier kernel
would not. Pairwise was slightly less accurate and needs 40 registers. The benchmark, Nsight and roofline
numbers earlier in this README were measured with the serial loop. The timings above show the two run at the
same speed (0.96–1.01×), but those earlier runs were not repeated.

**Still not fixed, and in one case not explained:**
- **Maximum relative error stays at about 2.2e-6** for every variant, including fp64. It comes from rounding
  `x − m` before `expf` on the smallest outputs, not from the sum, so a better accumulator can't remove it.
- **On uniform inputs, PyTorch is still about 2× more accurate** (row-sum error about 9e-8 vs 1.9e-7), even at
  4K columns, where each thread adds only 16 terms. The per-thread sum is not the cause, since no variant
  changes it. I haven't found the cause; the output stage and `expf` are the suspects I haven't tested.

## How this applies to FFT convolution

*A byte-count model only. Nothing here is implemented or measured in this repo.*

FFT convolution computes `y = IFFT(FFT(x) · H)`, where `H` is the filter's spectrum, computed once. It has the
same shape of problem as add + RMSNorm: a chain of cheap steps, each reading and writing a whole array. So the
same question decides it: how many bytes cross DRAM per element? Each element is a complex fp32 number, 8 bytes.
I count `H` as free because it is reused across a batch of signals and stays in cache, the same assumption I
made for RMSNorm's weight vector.

| Approach | Kernels | DRAM traffic per element | Bytes per element |
| --- | --- | --- | ---: |
| Three separate kernels (cuFFT, multiply, cuFFT) | 3 | FFT: read x, write X (16). Multiply: read X, write X·H (16). IFFT: read, write y (16) | **48** |
| cuFFT with a store callback | 2 | The multiply runs inside the FFT's store: FFT read x, write X·H (16). IFFT read, write y (16) | **32** |
| cuFFT Device Extensions (cuFFTDx), one fused kernel | 1 | Read x once, write y once; the FFT, multiply and IFFT happen in registers and shared memory | **16** |

**Is it memory-bound?** A complex FFT of length N costs about 5·N·log2(N) FLOPs, so 5·log2(N) per element. At
N = 4,096 that is 60 per element, plus 6 for the complex multiply: 126 FLOPs per element for the whole
convolution. That gives 126 / 48 = 2.6 FLOP per byte for three kernels and 126 / 16 = 7.9 for cuFFTDx. Both are
far below the 4090's ridge point (82.6 TFLOP/s / 1,008 GB/s = 82 FLOP per byte). So the convolution is
memory-bound, and time ≈ bytes / bandwidth. The model predicts **1.5×** for callbacks and **3×** for cuFFTDx,
both relative to three kernels.

**Where this repo says the prediction would break:**
- **Cache.** The 4K-token result applies directly. If the intermediate spectrum fits in the 72 MB L2, the three
  kernels re-read it from cache, not DRAM, and the fused versions gain far less than 3×. Fusion pays only above
  roughly 72 MB of intermediate, which is 9.4M complex elements, and possibly earlier, since the input streams
  through the same cache.
- **Passes.** The 16-byte figure assumes one read and one write per FFT. That holds when one FFT fits on chip, the
  sizes cuFFTDx is built for. A large cuFFT transform can take several passes over memory, so the
  separate-kernel version could cost more than 48 bytes.
- **Occupancy.** A fused kernel that holds a whole FFT in registers can run into the same limit as my attention
  kernels: too many registers per thread, too few warps per SM, latency-bound under both roofs.

**How I would check it**, with the method from this repo:
1. Commit the byte counts above as predictions before measuring.
2. Time all three versions with a warm and a cold L2.
3. Read `dram__bytes_read.sum` and `dram__bytes_write.sum` from Nsight Compute for each kernel, and compare them
   with the 48 / 32 / 16 counts.

## Reproduce

```bash
nvidia-smi                                   # confirm a GPU
pip install -r requirements.txt
pip install -e . --no-build-isolation        # builds fused_kernels._C (set TORCH_CUDA_ARCH_LIST to your GPU)
pytest                                       # CUDA tests + CPU NumPy-port tests
python bench/bench.py                        # results/bench.csv, results/bench_env.txt
scripts/ncu_all.sh                           # Nsight Compute reports, results/ncu_metrics.csv, results/ncu_summary.md
python bench/roofline.py                     # results/roofline.png (measured when ncu_metrics.csv exists)
python bench/bench.py --cold-vs-warm         # results/cold_vs_warm.{csv,md}; --cold times everything with a cold L2
python bench/machine_numbers.py              # perf model: copy bandwidth + launch overhead of this GPU
python bench/perf_model.py                   # predictions (results/predictions.csv), before measuring
python bench/measure_for_model.py            # warm + cold measurements of the same cases
python bench/ncu_bytes.py                    # Nsight DRAM bytes vs counted bytes
python bench/perf_report.py                  # results/perf_model.md + results/perf_model.png
python bench/occupancy.py                    # theoretical occupancy from the ptxas report in logs/03_build.log
python bench/readme_figures.py               # results/fig_{fusion,roofline,perf_model}.png (no GPU needed)
scripts/sanitize.sh                          # compute-sanitizer memcheck / racecheck / synccheck
```

On Colab (T4) the build and tests work; Nsight Compute usually doesn't (performance counters are locked), so
profile on a rented L4/A10/A100 VM. To see registers, shared memory and spills per kernel:
`FK_PTXAS_VERBOSE=1 pip install -e . --no-build-isolation -v`.

`scripts/run_all_gpu.sh` runs everything above in order, logs each step to `logs/` and packs results and logs
into one tarball (`GPU_RUNBOOK.md`). Free GitHub Actions runners have no GPU. The CUDA tests ran on the RTX 4090
named above; pytest summary: `261 passed in 1.39s`.

## Layout

```text
csrc/common.cuh       input checks, warp/block reductions
csrc/rmsnorm.cu       rmsnorm + fused add_rmsnorm (float4 path and scalar fallback)
csrc/softmax.cu       online softmax (1 read pass + write) and 3-pass softmax (ablation)
csrc/attention.cu     attention v1 / v2 / v3
csrc/bindings.cpp     pybind11 module fused_kernels._C
fused_kernels/        Python API
tests/                pytest: CUDA kernels vs fp64 references, plus NumPy ports runnable on CPU
bench/bench.py        latency, GB/s, % of peak, TFLOP/s, speedups for all kernels and baselines
bench/profile_one.py  one launch of one kernel, for ncu / compute-sanitizer
bench/roofline.py     roofline from ncu_metrics.csv (or bench.csv)
bench/occupancy.py    theoretical occupancy per kernel from the compiler's register/shared-memory report
bench/readme_figures.py  the three plots at the top of this README, from results/*.csv
bench/ncu_summary.py  one row per Nsight report: throughput %, occupancy, top stalls, bound
bench/perf_model.py   roofline performance model (with machine_numbers, measure_for_model, ncu_bytes,
                      perf_report, flush_probe)
scripts/              run_all_gpu.sh (whole GPU pipeline + tarball), ncu_all.sh, sanitize.sh
results/, logs/       RTX 4090 container run (bench.csv, occupancy, logs/) and VM run (Nsight, perf model,
                      cold vs warm, logs/vm_nsight_run/)
GPU_RUNBOOK.md        machine setup, running the pipeline, copying results back, ERR_NVGPUCTRPERM
```

## API

```python
import fused_kernels as fk
y = fk.rmsnorm(x, w, eps=1e-6)                  # x [..., H], w [H], fp32 CUDA
y = fk.add_rmsnorm(x, residual, w, eps=1e-6)    # residual <- x + residual (in place), y = RMSNorm(residual) * w
p = fk.softmax(x)                               # last dim
o = fk.attention(q, k, v, causal=True)          # [..., N, D], D in {32, 64}; uses v2 (fastest measured)
o = fk.attention_version(q, k, v, True, 1)      # explicit version 1 / 2 / 3
```

## Design notes

**Fused residual add + RMSNorm.** One block per token. Pass 1 reads x and r as `float4`, writes h = x + r back
to the residual stream and accumulates Σh². A block reduction (warp `__shfl_xor_sync` butterfly, then one warp
over the per-warp partials) gives the row's sum. Pass 2 re-reads h (which this same thread wrote, so no race,
and usually from L2) and writes y. DRAM traffic is about 16·H bytes per row (read x, r; write r, y) versus about
24·H for `x + r` followed by a separate RMSNorm, which sets the expected speedup. A scalar kernel handles
H % 4 ≠ 0 or unaligned pointers.

**Online softmax.** Each thread keeps a running (max m, sum s) and rescales s by exp(m_old − m_new) when the max
grows. Two (m, s) pairs merge with the same rule, so the block reduces them like any other reduction. The row is
read once to reduce and once to write (3-pass softmax reads it three times; `softmax3` is kept for the ablation).
`-inf` entries are skipped, so masked rows work. A fully masked row gives NaN, matching PyTorch.

**Tiled attention.** Grid = (⌈N/64⌉, B·H), 64 threads, one query row per thread. K and V stream through shared
memory in tiles of Bc rows. Each row keeps (m, l, o[D]) in registers and applies the online-softmax update, so the
N×N matrix never exists and DRAM traffic is O(N·D) per head. For causal attention, tiles past the block's last
row are skipped entirely (about half the work).

| Version | Change | Expected effect | Measured (BH 32, N 2048 / 4096, causal, RTX 4090) |
| --- | --- | --- | --- |
| v1 | baseline, Bc = 64, rescale o[0..D) after every key | correct and memory-efficient but `expf` and the o update dominate | 1.610 / 6.218 ms |
| v2 | per-tile rescale: compute the Bc scores of a tile, take the tile max, rescale o once per tile (Bc = 32 to keep s[Bc] in registers) | about Bc× fewer rescales of o; fewer `expf` | **1.359 / 5.187 ms (−16%)** |
| v3 | v2 + coalesced Q loads / O stores via shared memory padded to D+1 (bank-conflict free) | one thread per row reads with a stride of D floats; this makes those loads coalesced | 1.508 / 6.075 ms (slower than v2; see Results) |

Out of scope for this project: split D across several threads per row for more parallelism at small N, and fp16/bf16
inputs with Tensor Core `mma.sync` for QKᵀ and PV, which is how production FlashAttention gets its throughput.

## Testing

Every kernel is compared to a float64 PyTorch reference on the same inputs (`tests/reference.py`).

| Kernel | Shapes | Special inputs | Tolerance (fp32) |
| --- | --- | --- | --- |
| RMSNorm (+ residual) | H = 4, 6, 896, 2048, 4096, 8192; rows = 1, 7, 512, 4096 | zeros (0, not NaN); 1e15 entry; unaligned pointer; residual bit-exact vs `x + r` | max error / row max ≤ 1e-5 |
| softmax (online and 3-pass) | cols = 1, 31, 32, 33, 1000, 4096, 32768 | values ~1e4; all equal; one −inf; all −inf (NaN like PyTorch) | max abs ≤ 1e-6; rows sum to 1 within 1e-5 |
| attention v1/v2/v3 | N = 1, 17, 63, 64, 65, 128, 1000, 2048; BH = 1, 12; causal on/off; D = 32, 64 | N not a multiple of the tile; causal row 0 = v[0]; Q × 100 | max abs ≤ 2e-5 (Q × 100: 2e-5 + eps·max\|S\|) |

Also: determinism (two runs are bit-identical; the reduction order is fixed), v2 and v3 bit-identical,
error vs N at 256/1024/4096, rejection of CPU/fp16/wrong-shape inputs, and `scripts/sanitize.sh`.

**Why these tolerances.** fp32 epsilon is 1.2e-7. A tree reduction of H terms has error growing like
log₂H · eps, about 1.5e-6 at H = 4096, so 1e-5 leaves a 5–10× margin. Attention outputs are O(1) weighted
averages, so 2e-5 absolute holds up to N in the low thousands. When Q is scaled ×100, scores reach about 400, and
rounding a score S to fp32 already perturbs exp(S) by about S·eps relative; the fp64 reference doesn't have that
error, so that one test's bound grows with max|S|. The NumPy ports measured 2.7e-5 there, against a bound of 7.5e-5.
Real bugs (a wrong index, a missing `__syncthreads`, a wrong mask) show up as errors of 1e-1 or more.

**CPU-only tests.** `tests/numpy_port.py` is a line-by-line NumPy float32 port of the kernels: the same
thread-strided loops, xor-shuffle reduction order, tile edges and online-softmax updates.
`tests/test_numpy_port.py` checks it against fp64 with the same tolerances, so the algorithms are tested on any
machine. It does not show that the CUDA compiles or is race-free; the GPU tests and compute-sanitizer cover that.

## Baselines, honestly

- **PyTorch eager**: `x + r` then `F.rms_norm`; `torch.softmax`; `F.scaled_dot_product_attention` (SDPA).
- **"cuBLAS" / unfused**: `softmax(q @ kᵀ / √d) @ v` with explicit matmuls (cuBLAS), which materializes the N×N
  matrix. TF32 is disabled so everything is true fp32.
- **CPU**: NumPy on the same data (attention only for N ≤ 1024).

In fp32 this attention is expected to be slower than SDPA, which uses heavily tuned kernels. The claims are:
faster than the unfused cuBLAS path at large N, memory that does not grow with N², and a measured, explained
improvement from each version. It does not beat FlashAttention.

## Limitations

fp32 only; head dim 32 or 64; self-attention (Nq = Nk) for causal; no backward pass. RMSNorm overflows once Σh²
exceeds the fp32 range, the same as a naive fp32 implementation: measured at about 6e17 when every entry of a
896-wide row is that large, and about 1.8e19 for a single large entry (`results/rmsnorm_overflow.md`). Past that
the output row is all zeros, not inf or NaN, so the failure is silent. On very long rows the original
softmax's error reached 1.1–1.4e-6 (98K–262K columns), from float32 rounding in the per-thread sums (G1 and F3).
The Kahan default fixes that for spread-out inputs ("Long-row softmax accuracy"). Two limits remain: a
maximum relative error of about 2.2e-6 from rounding before `expf`, and a 2× gap to PyTorch on uniform inputs
whose cause I haven't found.

Measured in the follow-up run (`results/gap_findings.md`, PyTorch 2.6 VM):
- **Run-to-run spread:** three full benchmark runs agree within 4.8% at every shape, and within 1.3% above
  100 µs (`results/bench_spread.md`).
- **SDPA backend on PyTorch 2.6: the MATH fallback.** `bench.py` passes 3-D `[BH, N, D]` tensors, and on
  PyTorch 2.6 every fused SDPA backend refuses 3-D input. So the PyTorch 2.6 attention comparisons
  (`cold_vs_warm*.csv`, where v2 is "3–4.6× faster than SDPA") are against PyTorch's unfused fallback, not a fused
  kernel. The main table above (PyTorch 2.14) ran a fused backend; which one was not recorded.
- **Warm PyTorch times at small shapes include CPU launch gaps:** at 1K tokens PyTorch's 7 kernels take 29 µs of
  GPU time inside a 108 µs warm measurement (`results/warm_anomaly.md`).

Measured in the second follow-up (`bench/followup2.py`, predictions in `results/followup2_predictions.md`):
- **SDPA with 4-D inputs** runs one fused CUTLASS kernel and is 1.3–2.6× faster than v2. `bench.py` still passes
  3-D tensors, which on PyTorch 2.6 makes SDPA fall back to its MATH path.
- **Nsight at 4K tokens without the profiler's per-kernel cache flush:** PyTorch's unfused path reads 67.5 MB
  from DRAM, the same as the fused kernel.
- **Long softmax rows:** our kernels read the row 2× (online) or 3× (3-pass) from DRAM past ~16K columns;
  PyTorch reads it once up to 65K. PyTorch's fp32 error there is 2–6× lower than ours.

The full list of predictions vs measurements, including every one that was wrong, is in
`results/gap_findings.md`.