#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
TMUX="${TMUX:-/home/wenlong/miniforge3-clean/bin/tmux}"
SESSION="${SESSION:-benchmark_terra_evaluator}"
RUN_ROOT="${RUN_ROOT:-$ROOT/agentic_training/benchmark_v1/runs/auto_after_sft2}"
mkdir -p "$RUN_ROOT"

if "$TMUX" has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION"
  exit 0
fi

COMMAND="cd '$ROOT' && RUN_ROOT='$RUN_ROOT' bash agentic_training/benchmark_v1/scripts/run_terra_after_local.sh >> '$RUN_ROOT/terra_console.log' 2>&1"
"$TMUX" new-session -d -s "$SESSION" -c "$ROOT" "$COMMAND"
echo "started tmux session: $SESSION"
echo "log: $RUN_ROOT/terra_evaluation.log"
