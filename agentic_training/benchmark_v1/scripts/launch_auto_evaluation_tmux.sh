#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
TMUX="${TMUX:-/home/wenlong/miniforge3-clean/bin/tmux}"
SESSION="${SESSION:-benchmark_after_sft2}"
RUN_ROOT="${RUN_ROOT:-$ROOT/agentic_training/benchmark_v1/runs/auto_after_sft2}"
CHECKPOINT_OVERRIDE="${CHECKPOINT_OVERRIDE:-}"
mkdir -p "$RUN_ROOT"

if "$TMUX" has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION"
  exit 0
fi

COMMAND="cd '$ROOT' && RUN_ROOT='$RUN_ROOT' CHECKPOINT_OVERRIDE='$CHECKPOINT_OVERRIDE' bash agentic_training/benchmark_v1/scripts/watch_train_and_evaluate.sh >> '$RUN_ROOT/console.log' 2>&1"
"$TMUX" new-session -d -s "$SESSION" -c "$ROOT" "$COMMAND"
echo "started tmux session: $SESSION"
echo "log: $RUN_ROOT/pipeline.log"
