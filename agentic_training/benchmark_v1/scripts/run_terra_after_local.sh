#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
BENCH="$ROOT/agentic_training/benchmark_v1"
PYTHON="/home/wenlong/miniforge3-clean/envs/swift-vllm/bin/python"
export PATH="/home/wenlong/miniforge3-clean/envs/swift-vllm/bin:$PATH"
RUN_ROOT="${RUN_ROOT:-$BENCH/runs/auto_after_sft2}"
LOG="$RUN_ROOT/terra_evaluation.log"
mkdir -p "$RUN_ROOT"
cd "$ROOT"

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }

log "waiting for all 90 local trajectories and objective evaluation"
while true; do
  trajectories=$(find "$RUN_ROOT/tasks" -maxdepth 2 -type f -name trajectory.json 2>/dev/null | wc -l)
  if [[ "$trajectories" -eq 90 && -f "$RUN_ROOT/OBJECTIVE_EVALUATION_REPORT.md" ]]; then
    break
  fi
  log "local evaluation progress trajectories=$trajectories/90"
  sleep 60
done

log "starting GPT-5.6 Terra semantic review with configured concurrency=6"
"$PYTHON" "$BENCH/scripts/evaluate_agent.py" --run-root "$RUN_ROOT" 2>&1 | tee -a "$LOG"
log "generating GPT-5.6 Terra audited final report"
"$PYTHON" "$BENCH/scripts/generate_final_report.py" --run-root "$RUN_ROOT" \
  --model gpt-5.6-terra --reasoning-effort medium 2>&1 | tee -a "$LOG"
log "Terra evaluation complete"
