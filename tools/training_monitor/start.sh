#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MONITOR_ROOT="${1:-${PROJECT_ROOT}/runs}"
PORT="${2:-8766}"
SESSION="${TRAINING_MONITOR_SESSION:-training-monitor}"
PYTHON_BIN="${TRAINING_MONITOR_PYTHON:-/home/wenlong/miniforge3-clean/envs/swift-vllm/bin/python}"
LOG_DIR="${PROJECT_ROOT}/runs/training_monitor"

mkdir -p "${LOG_DIR}"

if screen -list | grep -q "[.]${SESSION}[[:space:]]"; then
  echo "monitor already running in screen session: ${SESSION}"
  exit 0
fi

if ss -ltn 2>/dev/null | grep -q ":${PORT}[[:space:]]"; then
  echo "port already in use: ${PORT}" >&2
  exit 1
fi

screen -DmS "${SESSION}" bash -lc "
  cd '${PROJECT_ROOT}'
  exec env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    '${PYTHON_BIN}' tools/training_monitor/monitor.py \
    --root '${MONITOR_ROOT}' --host 127.0.0.1 --port '${PORT}' \
    >> '${LOG_DIR}/monitor.log' 2>&1
"

sleep 1
if screen -list | grep -q "[.]${SESSION}[[:space:]]"; then
  echo "monitor started: session=${SESSION} url=http://127.0.0.1:${PORT} root=${MONITOR_ROOT}"
else
  echo "monitor failed to start; inspect ${LOG_DIR}/monitor.log" >&2
  exit 1
fi
