#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ENV_BIN="${ENV_BIN:-/home/wenlong/miniforge3-clean/envs/swift-vllm/bin}"
VLLM="${VLLM:-$ENV_BIN/vllm}"
BASE_MODEL="${BASE_MODEL:-/home/wenlong/.cache/modelscope/hub/models/Qwen/Qwen3___5-4B}"
LORA_PATH="${LORA_PATH:-$ROOT/agentic_training/checkpoints/current}"
MODEL_NAME="${MODEL_NAME:-sft2-checkpoint-468}"
PORT="${PORT:-8021}"

cd "$ROOT"
export PATH="$ENV_BIN:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
exec "$VLLM" serve "$BASE_MODEL" \
  --served-model-name base \
  --tensor-parallel-size 2 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.88 \
  --enable-lora \
  --max-lora-rank 32 \
  --lora-modules "$MODEL_NAME=$LORA_PATH" \
  --host 127.0.0.1 \
  --port "$PORT"
