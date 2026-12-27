# Prediction: where online softmax starts to beat the 3-pass version

Written and committed before the row-length sweep ran on a GPU. It is not to be edited after the results come in.
If the measurements disagree, the disagreement gets reported next to this file, not fixed in it.

## The question

Online softmax reads each row twice: once to find the max and sum together, once to write the output.
The 3-pass version reads it three times: max, then sum, then write. Both write the row once.

At every row length benchmarked so far (128 to 4,096 columns), the two tied at shapes too big for the cache,
for example 1.1735 ms each at 65,536 × 2,048. The explanation was that a row of 4,096 floats is only 16 KB, so when
a kernel reads a row again it is still in cache and the extra read costs almost nothing. Nsight supports that
explanation: the online kernel read the input from GPU memory once, not twice, at 16,384 × 2,048.

Neither row length nor the gap was measured above 4,096 columns. This sweep measures it.

## What the prediction is based on

From numbers already in this repo, measured on an RTX 4090:

| Quantity | Value | Source |
| --- | --- | --- |
| SMs | 128 | RTX 4090 spec |
| Blocks per SM, both softmax kernels | 6 (256 threads each, limited by threads) | `results/occupancy_theoretical.csv` |
| Rows being worked on at once | 128 × 6 = 768 (one block per row) | the two lines above |
| L1 per SM | about 128 KB, shared with shared memory (these kernels use 256 bytes of it) | RTX 4090 spec |
| L2 | 72 MB | RTX 4090 spec |
| Copy bandwidth | 915.5 GB/s | `results/machine_numbers.json` |

A re-read is cheap only if the row is still cached when it's read again. Between the first and the last read of a
row, the other 767 rows in flight are also streaming through the caches.

- **L1 (per SM):** 6 rows × 4 bytes × columns ≤ about 128 KB, so the rows fit up to roughly 5,000 columns.
  Beyond that, re-reads come from L2 instead. L2 is still fast enough that this should barely show.
- **L2 (shared):** 768 rows × 4 bytes × columns ≤ 72 MB, so the input rows fit up to roughly 23,000 columns.
  The output being written also passes through L2 and takes space. Counting it as well halves that to roughly
  12,000 columns.

Once re-reads go to GPU memory, the traffic per element is:
- online: 2 reads + 1 write = 3 units
- 3-pass: 3 reads + 1 write = 4 units

Both kernels are memory-bound, so time follows traffic, and the most online can win by is **4 / 3 ≈ 1.33×**.

The blocks don't run in step and the cache doesn't evict perfectly, so the change should be gradual rather than a
sharp jump.

## The prediction

The sweep holds the total input near 512 MiB at every row length. That is far bigger than L2, so the input
never fits in cache as a whole. The row count is a whole multiple of 768, so every size runs in full waves.

| Columns | 3-pass time ÷ online time | Online bandwidth (counted as read once + write once) |
| --- | --- | --- |
| 2,048 – 8,192 | 0.95 – 1.05 (a tie, as before) | about 90% of peak, as before |
| 12,288 – 24,576 | starts rising here: the gap opens somewhere in this range | starts falling |
| 32,768 | above 1.10 | |
| 65,536 – 262,144 | 1.20 – 1.33, never above 1.33 | 600 – 700 GB/s (fully spilled: ⅔ × 915 ≈ 610) |

Also:
- **Warm vs cold:** the same within 3% at every size, because 512 MiB of input never fits in L2 between runs.
- **Nsight (if a VM is used):** GPU-memory reads divided by the input size.
  - online: about 1.0 up to 8,192 columns, rising to about 2.0 by 65,536
  - 3-pass: about 1.0 up to 8,192 columns, rising to about 3.0 by 65,536
  - This is the direct evidence for *why* the time changes.
- **Correctness:** max error against float64 stays at or below 1e-6 at every size, for both kernels.

## What would prove this wrong

- **The ratio stays near 1.0 all the way to 262,144 columns.** Either the re-reads still come from cache in a way
  this model doesn't capture, or something other than memory traffic limits both kernels at long rows. The Nsight
  read bytes would tell which.
- **The ratio goes above 1.33.** Something besides the extra read is slowing the 3-pass kernel, since the byte count
  can't explain more than 4/3.
- **The ratio drops below 1.0.** The 3-pass kernel does less arithmetic per element: it computes one exp per element
  in its sum pass, where online computes two while it updates the running max and sum. That would mean the
  arithmetic matters more than the extra read. This is a guess about a possible cause, not something measured.
- **The gap opens well before 8,192 or well after 32,768 columns.** The cache-capacity estimate above is wrong,
  for example because L2 doesn't behave as one 72 MB pool for this access pattern.
