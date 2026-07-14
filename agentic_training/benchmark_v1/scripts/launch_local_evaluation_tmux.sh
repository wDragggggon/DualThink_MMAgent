#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
TMUX="${TMUX:-/home/wenlong/miniforge3-clean/bin/tmux}"
SESSION="${SESSION:-benchmark_checkpoint468}"
RUN_ROOT="${RUN_ROOT:-$ROOT/agentic_training/benchmark_v1/runs/auto_after_sft2}"
CHECKPOINT="${CHECKPOINT:?CHECKPOINT is required}"
PORT="${PORT:-8011}"
mkdir -p "$RUN_ROOT"

if "$TMUX" has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION"
  exit 0
fi

COMMAND="cd '$ROOT' && CHECKPOINT='$CHECKPOINT' RUN_ROOT='$RUN_ROOT' PORT='$PORT' bash agentic_training/benchmark_v1/scripts/run_local_evaluation.sh >> '$RUN_ROOT/console.log' 2>&1"
"$TMUX" new-session -d -s "$SESSION" -c "$ROOT" "$COMMAND"
echo "started tmux session: $SESSION"
echo "log: $RUN_ROOT/pipeline.log"
