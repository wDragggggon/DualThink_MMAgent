#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PIPELINE="$ROOT/agentic_training/sft3_targeted"
PYTHON="${PYTHON:-/home/wenlong/miniforge3-clean/envs/swift-vllm/bin/python}"
LOG_DIR="$PIPELINE/logs"
mkdir -p "$LOG_DIR" "$PIPELINE/reports"
cd "$ROOT"

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
echo "[$(stamp)] generating 600 SFT3 tasks"
"$PYTHON" "$PIPELINE/scripts/generate_problem_bank.py" --force
"$PYTHON" "$PIPELINE/scripts/audit.py"
"$PYTHON" "$PIPELINE/scripts/status.py"

echo "[$(stamp)] starting checkpoint-468 vLLM"
"$PIPELINE/scripts/launch_student_vllm.sh" >"$LOG_DIR/vllm.log" 2>&1 &
VLLM_PID=$!
cleanup_vllm() {
  if kill -0 "$VLLM_PID" 2>/dev/null; then
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup_vllm EXIT

for _ in $(seq 1 180); do
  if curl -fsS http://127.0.0.1:8021/v1/models >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "vLLM exited before becoming ready; see $LOG_DIR/vllm.log" >&2
    exit 2
  fi
  sleep 5
done
curl -fsS http://127.0.0.1:8021/v1/models >/dev/null

echo "[$(stamp)] running two real rollouts per task"
"$PYTHON" "$PIPELINE/scripts/rollout_student.py" --rollouts-per-task 2 --max-turns 20 --concurrency 8
"$PYTHON" "$PIPELINE/scripts/status.py"
cleanup_vllm
trap - EXIT

echo "[$(stamp)] starting six-way GPT-5.6 Luna review"
"$PYTHON" "$PIPELINE/scripts/teacher_repair.py" --backend codex --model gpt-5.6-luna --reasoning-effort medium --concurrency 6
"$PYTHON" "$PIPELINE/scripts/status.py"

echo "[$(stamp)] building 4500 quota-controlled samples"
"$PYTHON" "$PIPELINE/scripts/build_dataset.py"
"$PYTHON" "$PIPELINE/scripts/audit.py" --require-dataset
"$PYTHON" "$PIPELINE/scripts/status.py"
echo "[$(stamp)] SFT3 data pipeline completed"
