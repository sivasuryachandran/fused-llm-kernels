#!/usr/bin/env bash
# Follow-up measurements G1-G21, in order, one command. Each step logs to logs/gaps_run/NN_<step>.log.
# A failed or skipped step is recorded and the script moves on; the summary at the end lists pass/fail/skip.
# The predictions were committed before this ran: results/gap_predictions.md.
#
#   scripts/run_gaps.sh                     # everything
#   scripts/run_gaps.sh g13 g20             # only the named steps, in the order given
#
# Env vars: PYTHON (default python), STEP_TIMEOUT (seconds per step, default 1800).
# Needs: a CUDA GPU, nvcc, compute-sanitizer. Nsight steps (G4, G18's achieved-occupancy column, G19) need ncu
# with counter access (a VM where you are root); without it they are skipped and logged in SKIPPED.md.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PY=${PYTHON:-python}
STEP_TIMEOUT=${STEP_TIMEOUT:-1800}
LOG=logs/gaps_run
mkdir -p "$LOG" results
SUMMARY=$LOG/summary.txt
: > "$SUMMARY"

ALL_STEPS=(env build pytest g11_sanitize g12 g1 g2 g3 g4 g5 g6 g7 g8 g10 g13 g14 g17 g18 g19 g20 g21 g9 pack)
STEPS=("$@")
[[ ${#STEPS[@]} -eq 0 ]] && STEPS=("${ALL_STEPS[@]}")

# G9: sample clocks, temperature and power every 0.5 s for the whole run. Stopped on exit, whatever happens.
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,nounits -lms 500 \
  > "$LOG/clocks.csv" 2>/dev/null &
CLOCK_PID=$!
trap 'kill $CLOCK_PID 2>/dev/null' EXIT

step_env() {
  nvidia-smi
  nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.memory --format=csv
  echo "--- nvcc"; nvcc --version || echo "nvcc MISSING"
  echo "--- compute-sanitizer"; compute-sanitizer --version || echo "compute-sanitizer MISSING"
  echo "--- python / torch"
  $PY -c "import sys, torch; print(sys.version); print('torch', torch.__version__, 'cuda', torch.version.cuda, \
'available', torch.cuda.is_available()); print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())"
  echo "--- ncu"
  if ! command -v ncu > /dev/null; then
    echo "ncu not installed" > $LOG/NCU_STATUS
  else
    ncu --version
    # One tiny kernel under ncu. ERR_NVGPUCTRPERM = counters locked for this user (Docker containers on rented
    # hosts). Not worked around: the Nsight items are skipped and the reason logged (GPU_RUNBOOK.md section 5).
    ncu --metrics gpu__time_duration.sum -c 1 $PY -c "import torch; (torch.ones(1024, device='cuda') + 1).sum().item()" \
      > $LOG/ncu_probe_raw.txt 2>&1
    if grep -q "ERR_NVGPUCTRPERM" $LOG/ncu_probe_raw.txt; then
      echo "ERR_NVGPUCTRPERM: no permission to read GPU performance counters (see GPU_RUNBOOK.md section 5)" > $LOG/NCU_STATUS
    elif grep -q "gpu__time_duration.sum" $LOG/ncu_probe_raw.txt; then
      echo "OK" > $LOG/NCU_STATUS
    else
      echo "ncu probe failed, see $LOG/ncu_probe_raw.txt" > $LOG/NCU_STATUS
    fi
  fi
  echo "NCU_STATUS: $(cat $LOG/NCU_STATUS)"
}

step_build() {
  export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$($PY -c "import torch; print('%d.%d' % torch.cuda.get_device_capability())")}
  echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
  $PY -m pip install -q ninja pytest numpy matplotlib
  # -Xptxas -v writes registers / shared memory / spills per kernel into this log: G12 parses it.
  FK_PTXAS_VERBOSE=1 $PY -m pip install -v -e . --no-build-isolation
  $PY -c "import fused_kernels as fk; print('import OK', fk.__file__); print([n for n in fk.__all__])"
}

step_pytest() {
  # All tests: the original 261 plus the new ones (variants, N = 4,096 accuracy, RMSNorm overflow limit).
  $PY -m pytest -ra --junitxml=$LOG/pytest.xml
}

step_g11_sanitize() {
  PYTHON=$PY scripts/sanitize.sh
}

summary_status() {  # exit code -> word
  case $1 in 0) echo PASS ;; 3) echo SKIP ;; 124) echo TIMEOUT ;; *) echo "FAIL(rc=$1)" ;; esac
}

for step in "${STEPS[@]}"; do
  idx=0; for i in "${!ALL_STEPS[@]}"; do [[ ${ALL_STEPS[$i]} == "$step" ]] && idx=$i; done
  log=$(printf "%s/%02d_%s.log" "$LOG" "$idx" "$step")
  echo "=== [$idx] $step  ->  $log"
  start=$(date +%s)
  if [[ $step == pack ]]; then
    tarball="fused-llm-kernels_gaps_$(date +%Y%m%d_%H%M).tar.gz"
    # results/ and logs/gaps_run/ plus any Nsight reports; the summary is written before packing.
    tar -czf "$tarball" results "$LOG" 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}
    ls -lh "$tarball" | tee -a "$log"
    echo "TARBALL=$ROOT/$tarball" | tee -a "$log"
  elif declare -F "step_$step" > /dev/null; then
    timeout "$STEP_TIMEOUT" bash -c "$(declare -f "step_$step"); PY='$PY'; LOG='$LOG'; step_$step" > "$log" 2>&1
    rc=$?
  elif [[ $step =~ ^g[0-9]+$ ]]; then
    timeout "$STEP_TIMEOUT" $PY bench/gaps.py "--$step" > "$log" 2>&1
    rc=$?
  else
    echo "unknown step: $step"; continue
  fi
  secs=$(( $(date +%s) - start ))
  printf "%-14s %-12s %5ds  %s\n" "$step" "$(summary_status $rc)" "$secs" "$log" | tee -a "$SUMMARY"
  [[ $step != pack ]] && tail -n 2 "$log" | sed 's/^/    /'
done
echo "--- summary ($SUMMARY)"
cat "$SUMMARY"
[[ -f $LOG/SKIPPED.md ]] && { echo "--- skipped items ($LOG/SKIPPED.md)"; cat "$LOG/SKIPPED.md"; }
