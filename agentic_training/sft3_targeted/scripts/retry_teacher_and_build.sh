#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
exec bash "$ROOT/agentic_training/sft3_targeted/scripts/adaptive_repair_loop.sh" "$@"
