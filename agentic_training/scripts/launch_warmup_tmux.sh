#!/usr/bin/env bash

set -eo pipefail

PROJECT_ROOT="/newhome2/wenlong/project/DualThink_MMAgent"
CONDA_ROOT="/home/wenlong/miniforge3-clean"
SESSION_NAME="${SESSION_NAME:-protocol_warmup_qwen35_4b}"
BATCH_SIZE="${BATCH_SIZE:-1}"
RUN_NAME="${RUN_NAME:-qwen35_4b_protocol_warmup_r32_bs${BATCH_SIZE}}"
LOG_DIR="${PROJECT_ROOT}/agentic_training/work/training_runs/${RUN_NAME}"

mkdir -p "${LOG_DIR}"

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate swift-vllm
set -u
cd "${PROJECT_ROOT}"

echo "[launcher] conda_env=${CONDA_DEFAULT_ENV}"
echo "[launcher] python=$(command -v python)"
echo "[launcher] session=${SESSION_NAME}"

export BATCH_SIZE RUN_NAME
bash agentic_training/scripts/train_warmup_lora.sh 2>&1 | tee "${LOG_DIR}/train.log"
