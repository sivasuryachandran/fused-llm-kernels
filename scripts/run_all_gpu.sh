#!/usr/bin/env bash
# Everything that needs the GPU, in order, each step logged to logs/NN_<step>.log.
# A failed step is recorded and the script moves on; the summary at the end says what passed.
#
#   scripts/run_all_gpu.sh                 # all steps
#   scripts/run_all_gpu.sh env ncu_probe   # only the named steps (in the order given)
#
# Steps: env ncu_probe build pytest sanitize bench ncu roofline pack
# Opt-in steps (run only when named): softmax_rowlen ncu_softmax_rowlen
#   scripts/run_all_gpu.sh env build softmax_rowlen pack                     # timing only, works in a container
#   scripts/run_all_gpu.sh env ncu_probe build softmax_rowlen ncu_softmax_rowlen pack   # plus Nsight bytes (VM)
# Env vars: PYTHON (default python), MEASURED_GBPS (adds a "% of measured bandwidth" column to bench.csv),
#           STEP_TIMEOUT (seconds per step, default 3600) so a hung step can't burn GPU hours.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PY=${PYTHON:-python}
STEP_TIMEOUT=${STEP_TIMEOUT:-3600}
mkdir -p logs results
SUMMARY=logs/summary.txt

ALL_STEPS=(env ncu_probe build pytest sanitize bench ncu roofline pack)
STEPS=("$@")
[[ ${#STEPS[@]} -eq 0 ]] && STEPS=("${ALL_STEPS[@]}")

step_env() {
  nvidia-smi
  nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.memory --format=csv
  echo "--- nvcc"; nvcc --version || echo "nvcc MISSING"
  echo "--- ncu"; ncu --version || echo "ncu MISSING"
  echo "--- compute-sanitizer"; compute-sanitizer --version || echo "compute-sanitizer MISSING"
  echo "--- python / torch"
  $PY -c "import sys, torch; print(sys.version); print('torch', torch.__version__, 'cuda', torch.version.cuda, \
'available', torch.cuda.is_available()); print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())"
  # The extension must be compiled with the same CUDA major version PyTorch was built with.
  $PY - <<'EOF'
import re, subprocess, torch
out = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout
m = re.search(r"release (\d+)\.(\d+)", out)
if m and torch.version.cuda:
    nv, tc = m.group(1), torch.version.cuda.split(".")[0]
    print(f"nvcc CUDA {m.group(1)}.{m.group(2)} vs torch CUDA {torch.version.cuda}:", "OK" if nv == tc else "MAJOR VERSION MISMATCH")
EOF
}

step_ncu_probe() {
  # One tiny kernel under ncu. ERR_NVGPUCTRPERM means GPU performance counters are locked for this user
  # (normal in Docker containers on rented hosts); see GPU_RUNBOOK.md.
  ncu --metrics gpu__time_duration.sum -c 1 $PY -c "import torch; x = torch.ones(1024, device='cuda'); (x + 1).sum().item()" \
    2>&1 | tee logs/ncu_probe_raw.txt
  if grep -q "ERR_NVGPUCTRPERM" logs/ncu_probe_raw.txt; then
    echo "NCU_PERMISSION_DENIED"; return 2
  fi
  grep -q "gpu__time_duration.sum" logs/ncu_probe_raw.txt
}

step_build() {
  # Build only for this GPU's architecture: much faster than PyTorch's default list.
  export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$($PY -c "import torch; print('%d.%d' % torch.cuda.get_device_capability())")}
  echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
  $PY -m pip install -q ninja pytest numpy matplotlib
  # -Xptxas -v prints registers / shared memory / spills per kernel into this log: the occupancy explanation.
  FK_PTXAS_VERBOSE=1 $PY -m pip install -v -e . --no-build-isolation
  $PY -c "import fused_kernels as fk; print('import OK', fk.__file__)"
}

step_pytest() {
  $PY -m pytest -ra --junitxml=logs/pytest.xml
}

step_sanitize() {
  PYTHON=$PY scripts/sanitize.sh
}

step_bench() {
  local extra=()
  [[ -n ${MEASURED_GBPS:-} ]] && extra+=(--measured-gbps "$MEASURED_GBPS")
  $PY bench/bench.py "${extra[@]}"
}

step_ncu() {
  if grep -q "NCU_PERMISSION_DENIED" logs/*ncu_probe.log 2>/dev/null; then
    echo "skipped: ncu probe showed ERR_NVGPUCTRPERM"; return 3
  fi
  PYTHON=$PY scripts/ncu_all.sh
}

step_roofline() {
  # Uses results/ncu_metrics.csv when ncu ran, otherwise the model-based numbers in results/bench.csv.
  $PY bench/roofline.py
}

step_softmax_rowlen() {
  # Online vs 3-pass softmax from 2K to 256K columns, warm and cold. Prediction: results/softmax_rowlen_prediction.md
  $PY -m pytest -q tests/test_softmax.py
  $PY bench/bench.py --softmax-rowlen
  $PY bench/softmax_rowlen_plot.py
}

step_ncu_softmax_rowlen() {
  if grep -q "NCU_PERMISSION_DENIED" logs/*ncu_probe.log 2>/dev/null; then
    echo "skipped: ncu probe showed ERR_NVGPUCTRPERM"; return 3
  fi
  $PY bench/ncu_softmax_rowlen.py
}

step_pack() {
  local gpu
  gpu=$($PY -c "import torch; print(torch.cuda.get_device_name().replace(' ', '_'))" 2>/dev/null || echo gpu)
  local tarball="fused-llm-kernels_results_${gpu}_$(date +%Y%m%d_%H%M).tar.gz"
  # results/ already holds the .ncu-rep files written by ncu_all.sh; the find catches any stray ones.
  find . -name "*.ncu-rep" -not -path "./results/*" -print0 | xargs -0 -I{} cp {} results/ 2>/dev/null
  tar -czf "$tarball" results logs
  ls -lh "$tarball"
  echo "TARBALL=$ROOT/$tarball"
}

for step in "${STEPS[@]}"; do
  # Number logs by the step's fixed position in the pipeline, so running steps one at a time never overwrites a log.
  idx=0; for i in "${!ALL_STEPS[@]}"; do [[ ${ALL_STEPS[$i]} == "$step" ]] && idx=$((i + 1)); done
  log=$(printf "logs/%02d_%s.log" "$idx" "$step")
  if ! declare -F "step_$step" > /dev/null; then echo "unknown step: $step"; continue; fi
  echo "=== [$idx] $step  ->  $log"
  start=$(date +%s)
  if [[ $step == pack ]]; then  # pack must not try to include its own still-open log twice; run untimed
    step_pack 2>&1 | tee "$log"; rc=${PIPESTATUS[0]}
  else
    timeout "$STEP_TIMEOUT" bash -c "$(declare -f "step_$step"); PY='$PY'; MEASURED_GBPS='${MEASURED_GBPS:-}'; step_$step" \
      > "$log" 2>&1
    rc=$?
  fi
  secs=$(( $(date +%s) - start ))
  status=PASS; [[ $rc -ne 0 ]] && status="FAIL(rc=$rc)"; [[ $rc -eq 124 ]] && status="TIMEOUT"
  printf "%-10s %-14s %5ds  %s\n" "$step" "$status" "$secs" "$log" | tee -a "$SUMMARY"
  [[ $step != pack ]] && tail -n 3 "$log" | sed 's/^/    /'
done
echo "--- summary (logs/summary.txt)"; cat "$SUMMARY"
