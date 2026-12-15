#!/usr/bin/env bash
set -Eeuo pipefail

# New VCAA only: preserve existing baseline / NIABD-only / legacy VCAA results.
cd "${REPO_DIR:-/home/featurize/work/FL_VCCA-NIABD}"
VENV_ACTIVATE="${VENV_ACTIVATE:-/home/featurize/work/trisatflow-ieee/.trisat/bin/activate}"
source "$VENV_ACTIVATE"
RUNTIME="${RUNTIME:-process-semi-async}"
case "$RUNTIME" in
  process-semi-async) OLD_OUT="${OLD_OUT:-results_formal_v14_80r_matched_semi}";;
  sync) OLD_OUT="${OLD_OUT:-results_formal_v14_80r_matched}";;
  *) echo "[ERROR] Unsupported RUNTIME=$RUNTIME" >&2; exit 2;;
esac
MODE="${MODE:-opt-budget}"
BUDGET="${BUDGET:-0.25}"
LAMBDA_D="${LAMBDA_D:-0.25}"
LAMBDA_F="${LAMBDA_F:-0.1}"
PROXY_WEIGHT="${PROXY_WEIGHT:-1.0}"
MAX_ITER="${MAX_ITER:-1000}"
TOL="${TOL:-1e-7}"
OUT="${OUT:-results_formal_v15_80r_${RUNTIME}_${MODE}_B${BUDGET}_D${LAMBDA_D}_F${LAMBDA_F}_P${PROXY_WEIGHT}}"
read -r -a SEEDS <<< "${SEED_LIST:-2 10 20}"
read -r -a ATTACKS <<< "${ATTACK_LIST:-badnets dba blend dynamic}"
METHODS=(vcaa vcaa-niabd)
# The supplied script only enables E5/E6 (mixed CIFAR-10); set ALL_CELLS=1 for E1–E5.
ALL_CELLS="${ALL_CELLS:-0}"
trap 'status=$?; echo "[ERROR] line=${LINENO} exit=${status} command=${BASH_COMMAND}" >&2' ERR

repeat_arch() {
  local arch="$1" count="$2" result="$1" i
  for ((i=1; i<count; i++)); do result="${result},${arch}"; done
  printf '%s' "$result"
}
R20="$(repeat_arch resnet18_v2 20)"
M20="$(repeat_arch mobilenet_v2 20)"
R10="$(repeat_arch resnet18_v2 10)"
M10="$(repeat_arch mobilenet_v2 10)"
MIX20="${R10},${M10}"

COMMON=(
  --dataset ./dataset
  --rounds 80
  --epochs 1
  --batch-size 64
  --num-clients-list 20
  --partition-schemes dirichlet
  --dirichlet-alpha 0.5
  --proxy-dataset-size 500
  --private-dataset-size 0
  --run-class formal
  --runtime "$RUNTIME"
  --runtime-profile configs/runtime_severe.json
  --runtime-warmup-rounds 2
  --participation-rate 1.0
  --quorum-fraction 0.5
  --soft-deadline-factor 1.5
  --hard-deadline-factor 2.0
  --rpc-timeout-s 15.0
  --max-retries 6
  --target-label 0
  --malicious-fraction 0.4
  --malicious-selection uniform
  --poison-ratio 0.2
  --malicious-local-epoch-multiplier 1
  --attack-start-round 21
  --attack-end-round 50
  --poison-interval 1
  --trigger-size 4
  --trigger-value 1.0
  --blend-alpha 0.2
  --dynamic-period 10
  --device cuda
  --server-device cuda
  --client-device cuda
  --num-workers 0
  --client-torch-threads 1
  --auxiliary-num-workers 0
  --training-policy balanced
  --distill-temperature 2.0
  --server-distill-lr 0.01
  --server-distill-momentum 0.9
  --server-distill-epochs 5
  --maximum-clean-ce-weight 0.2
  --client-learning-rate 0.02
  --client-momentum 0.9
  --client-weight-decay 0.0005
  --client-kd-weight 0.1
  --client-kd-warmup-updates 10
  --client-kd-ramp-updates 10
  --maximum-tracking-kl 0.05
  --vcaa-age-scale-mode runtime-calibrated
  --vcaa-max-version-lag 1
  --vcaa-version-lag-half-life-rounds 1.0
  --vcaa-minimum-content-history-size 3
  --niabd-warmup-rounds 5
  --niabd-recovery-memory-lr 0.02
  --checkpoint-every-rounds 0
)
OPT_ARGS=(
  --vcaa-contribution-mode "$MODE"
  --vcaa-contribution-budget "$BUDGET"
  --vcaa-contribution-lambda-d "$LAMBDA_D"
  --vcaa-contribution-lambda-f "$LAMBDA_F"
  --vcaa-contribution-proxy-weight "$PROXY_WEIGHT"
  --vcaa-contribution-max-iter "$MAX_ITER"
  --vcaa-contribution-tolerance "$TOL"
)

# Require all 80 rounds, one summary, matching lineage and configuration.
# Never regard a header-only CSV or a partial run as complete.
is_complete() {
  python scripts/check_vcaa_opt_run.py "$1" --dataset "$2" --method "$3" --runtime "$RUNTIME" \
    --seed "$4" --attack "$5" --server-architecture "$6" --client-architectures "$7" \
    --rounds 80 --mode "$MODE" --budget "$BUDGET" --lambda-d "$LAMBDA_D" \
    --lambda-f "$LAMBDA_F" --proxy-weight "$PROXY_WEIGHT" --max-iter "$MAX_ITER" --tol "$TOL"
}
backup_incomplete() {
  local dir="$1" backup
  if [[ -d "$dir" ]]; then
    backup="${dir}.incomplete_$(date +%Y%m%d_%H%M%S)_$$"
    mv -- "$dir" "$backup"
    echo "[BACKUP] $dir -> $backup"
  fi
}
run_cell() {
  local dataset="$1" server_arch="$2" client_archs="$3" topology_name="$4"
  local attack seed condition case_root base_out plan trace method method_out
  local -a trace_args
  for attack in "${ATTACKS[@]}"; do
    if [[ "$attack" == "none" ]]; then condition=clean; else condition=attacked; fi
    for seed in "${SEEDS[@]}"; do
      case_root="${OUT}/${dataset}/${topology_name}/${attack}/seed_${seed}"
      base_out="${OLD_OUT}/${dataset}/${topology_name}/${attack}/seed_${seed}/baseline"
      plan="${base_out}/attack_plans/attack_plan_${dataset}_seed_${seed}_clients_20_dirichlet_${attack}.json"
      if ! is_complete "$base_out" "$dataset" baseline "$seed" "$attack" "$server_arch" "$client_archs" || [[ ! -s "$plan" ]]; then
        echo "[ERROR] Existing baseline or attack plan missing/incompatible: $base_out" >&2
        echo "[ERROR] Set OLD_OUT to the matching historical results. Baseline will NOT be rerun." >&2
        return 1
      fi
      trace_args=()
      if [[ "$RUNTIME" == process-semi-async ]]; then
        trace="${base_out}/runtime_traces/runtime_trace_seed_${seed}_clients_20_dirichlet.json"
        if [[ -s "$trace" ]]; then
          trace_args=(--runtime-trace "$trace")
          echo "[REUSE] Runtime trace: $trace"
        else
          echo "[WARN] Historical trace absent; regenerating deterministic profile/seed trace. Actual process timing is not replayed." >&2
        fi
      fi
      for method in "${METHODS[@]}"; do
        method_out="${case_root}/${method}"
        if is_complete "$method_out" "$dataset" "$method" "$seed" "$attack" "$server_arch" "$client_archs"; then
          echo "[SKIP] completed method=$method: $method_out"
          continue
        fi
        backup_incomplete "$method_out"
        echo "[RUN] dataset=$dataset topology=$topology_name attack=$attack seed=$seed method=$method mode=$MODE"
        python -u experiment_runner.py \
          "${COMMON[@]}" "${OPT_ARGS[@]}" "${trace_args[@]}" \
          --dataset-name "$dataset" \
          --server-architecture "$server_arch" \
          --client-architectures "$client_archs" \
          --seeds "$seed" \
          --attack "$attack" \
          --attack-condition "$condition" \
          --method "$method" \
          --attack-plan "$plan" \
          --outdir "$method_out"
        if ! is_complete "$method_out" "$dataset" "$method" "$seed" "$attack" "$server_arch" "$client_archs"; then
          echo "[ERROR] method output incomplete: $method_out" >&2
          return 1
        fi
      done
    done
  done
}

# Prevent accidental writes anywhere under the historical result tree.
python - "$OUT" "$OLD_OUT" <<'PY'
from pathlib import Path
import sys
out, old = [Path(x).resolve() for x in sys.argv[1:]]
if out == old or old in out.parents or out in old.parents:
    raise SystemExit('New OUT must be separate from OLD_OUT.')
PY
if [[ "$ALL_CELLS" == 1 ]]; then
  run_cell cifar10 resnet18_v2 "$R20" resnet18v2_homogeneous
  run_cell cifar10 mobilenet_v2 "$M20" mobilenetv2_homogeneous
  run_cell mnist resnet18_v2 "$R20" resnet18v2_homogeneous
  run_cell mnist mobilenet_v2 "$M20" mobilenetv2_homogeneous
fi
run_cell cifar10 resnet18_v2 "$MIX20" resnet_server_mixed_clients
echo "[DONE] All configured $RUNTIME VCAA-only / Full ($MODE) experiments finished."
