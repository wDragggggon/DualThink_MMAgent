#!/usr/bin/env bash
set -euo pipefail

ROOT="/newhome2/wenlong/project/DualThink_MMAgent"
RUN_ROOT="${ROOT}/runs/gpt54_problem_solving"

cd "${ROOT}"
mkdir -p "${RUN_ROOT}"

exec python3 tools/teacher_rollout/gpt54_harness_rollout.py \
  --run-root "${RUN_ROOT}" \
  --model gpt-5.4 \
  --reasoning-effort medium \
  --concurrency 6 \
  --max-turns 18 \
  --sandbox process \
  --allow-unsafe-process \
  --call-retries 5 \
  --schema-retries 3 \
  --max-attempts 0 \
  --retry-delay 10 \
  >> "${RUN_ROOT}/runner.log" 2>&1
