#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
BENCH="$ROOT/agentic_training/benchmark_v1"
TRAIN_OUT="$ROOT/agentic_training/artifacts/qwen35_4b_sft2_500tasks_r32_swanlab"
PYTHON="/home/wenlong/miniforge3-clean/envs/swift-vllm/bin/python"
VLLM="/home/wenlong/miniforge3-clean/envs/swift-vllm/bin/vllm"
export PATH="/home/wenlong/miniforge3-clean/envs/swift-vllm/bin:$PATH"
RUN_ROOT="${RUN_ROOT:-$BENCH/runs/auto_after_sft2}"
PORT="${PORT:-8011}"
CHECKPOINT_OVERRIDE="${CHECKPOINT_OVERRIDE:-}"
LOG="$RUN_ROOT/pipeline.log"
mkdir -p "$RUN_ROOT"
cd "$ROOT"

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
cleanup() {
  if [[ -n "${VLLM_PID:-}" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
    kill "$VLLM_PID" || true
    wait "$VLLM_PID" || true
  fi
}
trap cleanup EXIT

log "watcher started"
if [[ -z "$CHECKPOINT_OVERRIDE" ]]; then
  while pgrep -f 'qwen35_4b_sft2_500tasks_r32_swanlab' >/dev/null; do
    step=$(tail -n 1 "$TRAIN_OUT/logging.jsonl" 2>/dev/null | sed -n 's/.*"global_step\/max_steps": "\([0-9]*\)\/\([0-9]*\)".*/\1\/\2/p')
    log "training still running step=${step:-unknown}"
    sleep 60
  done

  latest_step=$(grep -o '"global_step/max_steps": "[0-9]*/[0-9]*"' "$TRAIN_OUT/logging.jsonl" | tail -n 1 | grep -oE '[0-9]+/[0-9]+' || true)
  current=${latest_step%/*}; maximum=${latest_step#*/}
  if [[ -z "$latest_step" || "$current" != "$maximum" ]]; then
    log "training stopped before completion latest_step=${latest_step:-missing}; benchmark not started"
    exit 3
  fi
  log "training completed at $latest_step"
  CHECKPOINT=$("$PYTHON" "$BENCH/scripts/select_best_checkpoint.py" "$TRAIN_OUT")
else
  CHECKPOINT=$(realpath "$CHECKPOINT_OVERRIDE")
  if [[ ! -f "$CHECKPOINT/adapter_model.safetensors" || ! -f "$CHECKPOINT/trainer_state.json" ]]; then
    log "checkpoint override is incomplete: $CHECKPOINT"
    exit 3
  fi
  log "using explicit checkpoint override=$CHECKPOINT"
fi
printf '%s\n' "$CHECKPOINT" > "$RUN_ROOT/SELECTED_CHECKPOINT.txt"
log "selected checkpoint=$CHECKPOINT"

export CUDA_VISIBLE_DEVICES=0,1
log "starting vLLM on port $PORT"
"$VLLM" serve /home/wenlong/.cache/modelscope/hub/models/Qwen/Qwen3___5-4B \
  --served-model-name base --tensor-parallel-size 2 --dtype bfloat16 \
  --max-model-len 8192 --gpu-memory-utilization 0.88 \
  --enable-lora --max-lora-rank 32 --lora-modules "sft2-agent=$CHECKPOINT" \
  --host 127.0.0.1 --port "$PORT" > "$RUN_ROOT/vllm.log" 2>&1 &
VLLM_PID=$!
for _ in $(seq 1 180); do
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then break; fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then tail -n 100 "$RUN_ROOT/vllm.log" | tee -a "$LOG"; exit 4; fi
  sleep 5
done
curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null

log "running 90 benchmark tasks"
"$PYTHON" "$BENCH/scripts/run_benchmark.py" --run-root "$RUN_ROOT" \
  --base-url "http://127.0.0.1:$PORT/v1" --model sft2-agent 2>&1 | tee -a "$LOG"
kill "$VLLM_PID" || true
wait "$VLLM_PID" || true
unset VLLM_PID

log "running objective and GPT-5.6 Luna semantic evaluators"
"$PYTHON" "$BENCH/scripts/evaluate_agent.py" --run-root "$RUN_ROOT" 2>&1 | tee -a "$LOG"
log "generating final audited report"
"$PYTHON" "$BENCH/scripts/generate_final_report.py" --run-root "$RUN_ROOT" \
  --model gpt-5.6-terra --reasoning-effort medium 2>&1 | tee -a "$LOG"
log "benchmark evaluation complete"
