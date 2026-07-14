#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PIPE="$ROOT/agentic_training/sft2_pipeline"
DATA="$PIPE/data"
LOG="$PIPE/logs"
PYTHON="/home/wenlong/miniforge3-clean/envs/swift-vllm/bin/python"
export PATH="/home/wenlong/miniforge3-clean/envs/swift-vllm/bin:$PATH"
mkdir -p "$LOG"
cd "$ROOT"

stage() { date '+[%F %T]'; echo " stage=$1"; }
cleanup() {
  if [[ -n "${VLLM_PID:-}" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
    kill "$VLLM_PID" || true
    wait "$VLLM_PID" || true
  fi
}
trap cleanup EXIT

stage generate
"$PYTHON" "$PIPE/scripts/generate_problem_bank.py" --force
"$PYTHON" "$PIPE/scripts/audit_problem_bank.py"

SELECTED_COUNT=$(find "$DATA/selected_rollouts" -maxdepth 1 -type f -name '*.json' 2>/dev/null | wc -l)
if (( SELECTED_COUNT < 500 )); then
  stage vllm_start
  bash "$PIPE/scripts/launch_student_vllm.sh" >"$LOG/vllm.log" 2>&1 &
  VLLM_PID=$!
  for _ in $(seq 1 180); do
    if curl -fsS http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then break; fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then tail -n 100 "$LOG/vllm.log"; exit 3; fi
    sleep 5
  done
  curl -fsS http://127.0.0.1:8000/v1/models >/dev/null

  stage rollout
  "$PYTHON" "$PIPE/scripts/rollout_student.py" \
    --rollouts-per-task 2 --max-turns 20 --concurrency 8

  stage vllm_stop
  kill "$VLLM_PID" || true
  wait "$VLLM_PID" || true
  unset VLLM_PID
else
  stage rollout_skip_complete
fi

if [[ -s "$PIPE/reports/TEACHER_CORRECTION_REPORT.json" ]]; then
  stage teacher_skip_complete
else
  stage teacher
  "$PYTHON" "$PIPE/scripts/teacher_repair.py" \
    --backend codex --model gpt-5.6-luna --reasoning-effort medium --concurrency 6
fi

if [[ -s "$DATA/rules/prompt_rules.json" ]]; then
  stage rules_skip_complete
else
  stage rules
  "$PYTHON" "$PIPE/scripts/extract_rules.py" \
    --backend codex --model gpt-5.6-luna --reasoning-effort medium
fi

stage dataset
"$PYTHON" "$PIPE/scripts/build_dataset.py" \
  --two-step-ratio 0.25 --min-samples 4200 --max-samples 8000
"$PYTHON" "$PIPE/scripts/filter_dataset_tokens.py" --max-length 4352 --min-samples 4000
"$PYTHON" "$PIPE/scripts/validate_dataset.py"

stage train
bash "$PIPE/scripts/train_sft2_lora.sh" 2>&1 | tee "$LOG/train_sft2.log"

stage complete
