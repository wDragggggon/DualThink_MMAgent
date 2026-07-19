#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export NO_PROXY="127.0.0.1,localhost,::1"

exec python3 -m tools.visual_agent.app \
  --host "${VISUAL_AGENT_HOST:-127.0.0.1}" \
  --port "${VISUAL_AGENT_PORT:-8780}" \
  --base-url "http://127.0.0.1:${MODEL_PORT:-8011}/v1" \
  --model "${MODEL_NAME:-visual-agent-model}" \
  --sandbox "${AGENT_HARNESS_SANDBOX:-bubblewrap}" \
  --allowed-input-root "$ROOT"
