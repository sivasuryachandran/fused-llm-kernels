#!/usr/bin/env bash
# Run kernels under compute-sanitizer: racecheck catches a missing __syncthreads even when tests pass by luck,
# memcheck catches out-of-bounds reads at tile edges (N not a multiple of the tile size).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
for tool in memcheck racecheck synccheck; do
  for args in "--kernel rmsnorm --rows 7 --H 896" "--kernel add_rmsnorm --rows 7 --H 6" \
              "--kernel softmax --rows 7 --H 1000" "--kernel softmax3 --rows 7 --H 33" \
              "--kernel attention --version 1 --BH 2 --N 130" "--kernel attention --version 2 --BH 2 --N 130" \
              "--kernel attention --version 3 --BH 2 --N 130" "--kernel attention --version 3 --BH 2 --N 65 --D 32 --non-causal"; do
    echo "== $tool $args"
    # shellcheck disable=SC2086
    compute-sanitizer --tool $tool --error-exitcode 1 $PY bench/profile_one.py $args
  done
done
echo "compute-sanitizer: all clean"
