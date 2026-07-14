#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ENV_BIN="${ENV_BIN:-/home/wenlong/miniforge3-clean/envs/swift-vllm/bin}"
VLLM="${VLLM:-$ENV_BIN/vllm}"
BASE_MODEL="${BASE_MODEL:-/home/wenlong/.cache/modelscope/hub/models/Qwen/Qwen3___5-4B}"
LORA_PATH="${LORA_PATH:-$ROOT/agentic_training/checkpoints/sft1-cold-start-150}"
PORT="${PORT:-8000}"

if pgrep -f 'torch.distributed.run.*qwen35_4b_sft1_diverse_r32_swanlab' >/dev/null; then
  echo "SFT-1 training is still using the GPUs. Wait for it to finish or stop it explicitly before launching vLLM." >&2
  exit 2
fi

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
  --lora-modules "sft1-agent=$LORA_PATH" \
  --host 127.0.0.1 \
  --port "$PORT"
