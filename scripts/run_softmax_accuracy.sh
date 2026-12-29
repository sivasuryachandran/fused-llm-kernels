#!/usr/bin/env bash
# Long-row softmax accuracy study, everything that needs the GPU, in order. Each step logs to logs/acc_*.log and the
# script keeps going if a step fails, so one bad step does not waste the rest of the rented time.
#   1. rebuild with ptxas -v: registers / spills for the original online kernel and every variant
#   2. check the build flags: no fast-math (it would let the compiler drop the Kahan compensation)
#   3. full pytest suite (466 existing + the new variant tests)
#   4. compute-sanitizer (memcheck, racecheck, synccheck, initcheck) on the variants
#   5. harness: SERIAL baseline first (its own files), then all variants with timing
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
mkdir -p logs results
step() { local name=$1; shift; echo "== $name: $*"; "$@" > "logs/acc_$name.log" 2>&1; echo "   exit $? (logs/acc_$name.log)"; }

{ nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv; nvcc --version | tail -2
  $PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"; } > logs/acc_env.log 2>&1

FK_PTXAS_VERBOSE=1 step build $PY -m pip install -e . --no-build-isolation -v
# ptxas prints "Compiling entry function '<mangled>'" then "Used N registers ... spill stores/loads". Keep the softmax ones.
grep -E "Compiling entry function '.*softmax|Used [0-9]+ registers|spill" logs/acc_build.log \
  | grep -A2 "softmax" > results/softmax_variant_ptxas.txt || true
echo "   ptxas lines: $(wc -l < results/softmax_variant_ptxas.txt) -> results/softmax_variant_ptxas.txt"
if grep -E "use_fast_math|--use_fast_math|-ffast-math|ftz=true|prec-div=false" logs/acc_build.log | grep -q softmax; then
  echo "   WARNING: a fast-math flag appears in the softmax compile line; Kahan results are not trustworthy"
else
  echo "   no fast-math flag on the softmax compile line"
fi
grep -E "nvcc.*softmax\.cu" logs/acc_build.log | head -1 > results/softmax_variant_nvcc_cmd.txt || true

step pytest $PY -m pytest -q tests
tail -1 logs/acc_pytest.log

step sanitize bash -c '
for tool in memcheck racecheck synccheck initcheck; do
  for acc in serial kahan pairwise fp64; do
    for shape in "--rows 7 --H 3000" "--rows 3 --H 100"; do
      echo "== $tool $acc $shape"
      compute-sanitizer --tool $tool --error-exitcode 1 '"$PY"' bench/profile_one.py --kernel softmax_variant --acc $acc $shape || exit 1
    done
  done
done; echo "variants: all clean"'
tail -1 logs/acc_sanitize.log

step baseline $PY bench/softmax_accuracy.py --variants serial --out results/softmax_accuracy_serial
step study $PY bench/softmax_accuracy.py --out results/softmax_accuracy
ls -l results/softmax_accuracy* results/softmax_variant_* 2>/dev/null
