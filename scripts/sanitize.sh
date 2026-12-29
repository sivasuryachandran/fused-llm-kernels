#!/usr/bin/env bash
# Run kernels under compute-sanitizer: racecheck catches a missing __syncthreads even when tests pass by luck,
# memcheck catches out-of-bounds reads at tile edges (N not a multiple of the tile size),
# synccheck catches __syncthreads in divergent code, initcheck catches reads of global memory never written.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
for tool in memcheck racecheck synccheck initcheck; do
  for args in "--kernel rmsnorm --rows 7 --H 896" "--kernel add_rmsnorm --rows 7 --H 6" \
              "--kernel softmax --rows 7 --H 1000" "--kernel softmax3 --rows 7 --H 33" \
              "--kernel attention --version 1 --BH 2 --N 130" "--kernel attention --version 2 --BH 2 --N 130" \
              "--kernel attention --version 3 --BH 2 --N 130" "--kernel attention --version 3 --BH 2 --N 65 --D 32 --non-causal" \
              "--kernel softmax_1exp --rows 7 --H 1000" \
              "--kernel attention_variant --version 1 --bc 32 --BH 2 --N 130" \
              "--kernel attention_variant --version 2 --bc 16 --BH 2 --N 130" \
              "--kernel attention_variant --version 2 --bc 64 --BH 2 --N 130" \
              "--kernel attention_variant --version 2 --bc 32 --fastexp --BH 2 --N 130" \
              "--kernel softmax_variant --acc serial --rows 7 --H 3000" \
              "--kernel softmax_variant --acc kahan --rows 7 --H 3000" \
              "--kernel softmax_variant --acc pairwise --rows 7 --H 3000" \
              "--kernel softmax_variant --acc fp64 --rows 7 --H 3000" \
              "--kernel softmax_variant --acc pairwise --rows 3 --H 100"; do
    echo "== $tool $args"
    # shellcheck disable=SC2086
    compute-sanitizer --tool $tool --error-exitcode 1 $PY bench/profile_one.py $args
  done
done
echo "compute-sanitizer: all clean"
