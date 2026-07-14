#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
BENCH="$ROOT/agentic_training/benchmark_v1"
PYTHON="/home/wenlong/miniforge3-clean/envs/swift-vllm/bin/python"
VLLM="/home/wenlong/miniforge3-clean/envs/swift-vllm/bin/vllm"
export PATH="/home/wenlong/miniforge3-clean/envs/swift-vllm/bin:$PATH"
CHECKPOINT="${CHECKPOINT:?CHECKPOINT is required}"
RUN_ROOT="${RUN_ROOT:-$BENCH/runs/auto_after_sft2}"
PORT="${PORT:-8011}"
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

CHECKPOINT="$(realpath "$CHECKPOINT")"
if [[ ! -f "$CHECKPOINT/adapter_model.safetensors" || ! -f "$CHECKPOINT/trainer_state.json" ]]; then
  log "checkpoint is incomplete: $CHECKPOINT"
  exit 3
fi
printf '%s\n' "$CHECKPOINT" > "$RUN_ROOT/SELECTED_CHECKPOINT.txt"
log "local evaluation selected checkpoint=$CHECKPOINT"

export CUDA_VISIBLE_DEVICES=0,1
log "starting local vLLM on port $PORT"
"$VLLM" serve /home/wenlong/.cache/modelscope/hub/models/Qwen/Qwen3___5-4B \
  --served-model-name base --tensor-parallel-size 2 --dtype bfloat16 \
  --max-model-len 8192 --gpu-memory-utilization 0.88 \
  --enable-lora --max-lora-rank 32 --lora-modules "sft2-agent=$CHECKPOINT" \
  --host 127.0.0.1 --port "$PORT" > "$RUN_ROOT/vllm.log" 2>&1 &
VLLM_PID=$!
for _ in $(seq 1 180); do
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then break; fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    tail -n 100 "$RUN_ROOT/vllm.log" | tee -a "$LOG"
    exit 4
  fi
  sleep 5
done
curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null

log "running 90 local benchmark tasks"
"$PYTHON" "$BENCH/scripts/run_benchmark.py" --run-root "$RUN_ROOT" \
  --base-url "http://127.0.0.1:$PORT/v1" --model sft2-agent 2>&1 | tee -a "$LOG"
kill "$VLLM_PID" || true
wait "$VLLM_PID" || true
unset VLLM_PID

log "running local objective evaluator"
"$PYTHON" "$BENCH/scripts/evaluate_agent.py" --run-root "$RUN_ROOT" --skip-semantic 2>&1 | tee -a "$LOG"
log "generating deterministic local report"
"$PYTHON" "$BENCH/scripts/generate_objective_report.py" --run-root "$RUN_ROOT" 2>&1 | tee -a "$LOG"
log "local benchmark evaluation complete"
