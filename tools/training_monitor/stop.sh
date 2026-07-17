#!/usr/bin/env bash
set -euo pipefail

SESSION="${TRAINING_MONITOR_SESSION:-training-monitor}"
if screen -list | grep -q "[.]${SESSION}[[:space:]]"; then
  screen -S "${SESSION}" -X quit
  echo "monitor stopped: ${SESSION}"
else
  echo "monitor is not running: ${SESSION}"
fi
