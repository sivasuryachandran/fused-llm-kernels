#!/usr/bin/env bash
# Profile every kernel version with Nsight Compute.
#   - results/<name>.ncu-rep   full reports (open in the Nsight Compute GUI; roofline is in the full set)
#   - results/ncu_metrics.csv  key metrics for every kernel, consumed by bench/roofline.py
# Needs access to GPU performance counters (root, or NVreg_RestrictProfilingToAdminUsers=0).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
PY=${PYTHON:-python}

METRICS=gpu__time_duration.sum,dram__bytes.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,\
launch__shared_mem_per_block_static,l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum,\
smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,\
smsp__sass_thread_inst_executed_op_ffma_pred_on.sum

# name | kernel regex | profile_one.py args
JOBS=(
  "rmsnorm|regex:rmsnorm_vec4_kernel|--kernel rmsnorm --rows 4096 --H 2048"
  "add_rmsnorm|regex:rmsnorm_vec4_kernel|--kernel add_rmsnorm --rows 4096 --H 2048"
  "softmax_online|regex:online_softmax_kernel|--kernel softmax --rows 4096 --H 4096"
  "softmax_3pass|regex:softmax3_kernel|--kernel softmax3 --rows 4096 --H 4096"
  "attn_v1|regex:flash_attn_fwd_v1|--kernel attention --version 1 --BH 32 --N 2048"
  "attn_v2_tile_rescale|regex:flash_attn_fwd_v2|--kernel attention --version 2 --BH 32 --N 2048"
  "attn_v3_coalesced_qo|regex:flash_attn_fwd_v3|--kernel attention --version 3 --BH 32 --N 2048"
)

: > results/ncu_metrics.csv
first=1
for job in "${JOBS[@]}"; do
  IFS='|' read -r name regex args <<< "$job"
  echo "== $name"
  # shellcheck disable=SC2086
  ncu --set full -k "$regex" -c 1 -f -o "results/$name" $PY bench/profile_one.py $args
  # shellcheck disable=SC2086
  ncu --csv --metrics "$METRICS" -k "$regex" -c 1 $PY bench/profile_one.py $args \
    | grep '^"' | sed "s/^/\"$name\",/" > "results/.tmp_$name.csv"
  if [[ $first == 1 ]]; then
    sed -n '1p' "results/.tmp_$name.csv" | sed 's/^"[^"]*",/"Job",/' >> results/ncu_metrics.csv; first=0
  fi
  sed -n '2,$p' "results/.tmp_$name.csv" >> results/ncu_metrics.csv
  rm "results/.tmp_$name.csv"
done
echo "wrote results/*.ncu-rep and results/ncu_metrics.csv"
echo "quick look:  ncu --import results/attn_v1.ncu-rep --page details --section SpeedOfLight --section Occupancy"
