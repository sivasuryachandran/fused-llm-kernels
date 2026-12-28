# Predictions for the second follow-up (F1–F4), before measurement

The first follow-up run (G1–G21) left four questions open. These checks answer them. Like
`results/gap_predictions.md`, this file is committed before anything runs and is not edited afterwards; the
comparison goes in `results/gap_findings.md`.

## F1 — G4 again, without Nsight's cache flush

G4 profiled PyTorch's unfused add + RMSNorm with Nsight's default `--cache-control all`, which flushes L2 before
**every** kernel. That hides exactly what G4 was meant to test: whether the 7 kernels re-read the 33.5 MB
intermediate `h` from L2 instead of DRAM. G4 measured 201.5 MB of DRAM reads (6 × 33.5 MB): every re-read from
DRAM, as the flush forces.

F1 profiles the whole op with `--cache-control none`, after a 256 MB write flush in the same process, so it
starts cold (like `bench.py --cold`) but keeps the L2 reuse between kernels.

- **PyTorch unfused, 4,096 × 2,048:** DRAM reads **between 100 and 170 MB**, below the flushed 201.5 MB because
  at least one re-read of `h` (or of an intermediate) hits L2.
- **Fused add + RMSNorm:** DRAM reads **67 MB ± 5%** (x and r, once). The same as with the flush: a one-kernel
  op has no reuse between kernels to lose.

## F2 — SDPA with 4-D inputs

The benchmark calls `F.scaled_dot_product_attention` with 3-D tensors `[BH, N, D]`. On PyTorch 2.6, G2 recorded
the warning "All fused kernels requires query, key and value to be 4 dimensional", and the call ran the MATH
backend (about 8 kernels). So G2's "which backends accept fp32" table tested 3-D input, not fp32.

F2 passes the same data as `[1, BH, N, D]`.

- **FLASH_ATTENTION refuses** (fp16/bf16 only). **CUDNN_ATTENTION refuses** fp32.
  **EFFICIENT_ATTENTION accepts fp32** and runs as **one CUTLASS kernel**.
- **Default choice with 4-D input:** the efficient backend, one kernel.
- **Time, TinyLlama BH 32, N 2,048, causal:** **0.8–1.3 ms**, close to the 0.977 ms SDPA time in the README's
  main table (PyTorch 2.14) and **faster than our v2** (1.43 ms on this GPU). At N 4,096: **faster than v2**
  (5.37 ms) by 1.2–1.6×.
- The earlier PyTorch 2.6 comparisons against SDPA (`cold_vs_warm*.csv`, 3.2–4.6× "faster than SDPA") are
  comparisons against the MATH fallback, not against a fused kernel.

## F3 — PyTorch's own fp32 error on long softmax rows

G1 measured 1.2–1.3e-6 max abs error for both our kernels at 98,304 and 262,144 columns, over the 1e-6 bound.
The NumPy port of the same algorithm reproduces it (1.04e-6 on 1,536 rows × 98,304), which points at float32
rounding in a long sum, not a kernel bug.

- **PyTorch's fp32 `torch.softmax` on the GPU, same inputs (3 × randn), is also above 1e-6** at 98,304 columns
  or more, between 5e-7 and 5e-6.
- **Our kernels' error is within 3× of PyTorch's** at every row length tested.

## F4 — Why our softmax slows down on long rows, and PyTorch doesn't

G1 found both our kernels drop from about 930 GB/s at 2K columns to about 600 GB/s from 16K columns up, while
`torch.softmax` stays faster than both from 8K to 98K columns (for example 1,080 µs vs 1,665 µs for online at
32K). Nsight on `online`, `3-pass` and `torch.softmax` at 4K, 16K, 32K, 65K and 262K columns:

- **Copies of the input read from DRAM** (prediction from `softmax_rowlen_prediction.md`): about 1.0 for both of
  ours at 4K, rising toward 2.0 (online) and 3.0 (3-pass) by 32K columns.
- **PyTorch reads about 1 copy** at row lengths where it is faster than our online kernel. **Hypothesis:** it
  keeps the row on-chip (shared memory or registers) between its passes, so its second pass doesn't go to DRAM.
- **Our online kernel's DRAM throughput is below 70% of peak** at 16K columns and up. If it reads about 2 copies,
  the extra copy alone explains roughly a 1.5× slowdown; the measured slowdown vs 2K columns is about 1.45–1.6×.
