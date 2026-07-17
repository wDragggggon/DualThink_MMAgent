#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SWIFT_ENV="${SWIFT_ENV:-/home/wenlong/miniforge3-clean/envs/swift-vllm}"
PYTHON_BIN="${PYTHON_BIN:-${SWIFT_ENV}/bin/python}"
SWIFT_ENTRY="${ROOT_DIR}/agentic_training/scripts/swift_qwen35_sft_entry.py"
MODEL_DIR="${MODEL_DIR:-/home/wenlong/.cache/modelscope/hub/models/Qwen/Qwen3___5-4B}"
TRAIN_DATA="${TRAIN_DATA:-${ROOT_DIR}/agentic_training/data/protocol_warmup_v1/messages/train.jsonl}"
VALID_DATA="${VALID_DATA:-${ROOT_DIR}/agentic_training/data/protocol_warmup_v1/messages/valid.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/agentic_training/artifacts/protocol_warmup_v1_qwen35_4b_lora}"

# Qwen3.5's 248k-token output head exceeds 24 GiB near 4.2k tokens even with
# batch 1 and checkpointing. A 4096 cap retains about 95% of training samples.
# Keep the effective global batch at 2 GPUs * 1 * 8 = 16.
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-2}"
MAX_LENGTH="${MAX_LENGTH:-4096}"

for path in "${PYTHON_BIN}" "${SWIFT_ENTRY}" "${MODEL_DIR}" "${TRAIN_DATA}" "${VALID_DATA}"; do
    if [[ ! -e "${path}" ]]; then
        echo "Required path does not exist: ${path}" >&2
        exit 1
    fi
done

mkdir -p "${OUTPUT_DIR}"

# Keep training independent of the local VPN, SSH session, and cloud dashboards.
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/dualthink-mpl-${USER}}"

echo "Training output: ${OUTPUT_DIR}"
echo "GPUs: ${CUDA_VISIBLE_DEVICES}; processes: ${NPROC_PER_NODE}"
echo "Per-device batch: ${PER_DEVICE_BATCH_SIZE}; accumulation: ${GRADIENT_ACCUMULATION_STEPS}"
echo "Loss: token-level causal cross-entropy on assistant output tokens only"

exec "${PYTHON_BIN}" -m torch.distributed.run \
    --standalone \
    --nnodes 1 \
    --nproc_per_node "${NPROC_PER_NODE}" \
    "${SWIFT_ENTRY}" \
    --model "${MODEL_DIR}" \
    --template qwen3_5 \
    --dataset "${TRAIN_DATA}" \
    --val_dataset "${VALID_DATA}" \
    --output_dir "${OUTPUT_DIR}" \
    --add_version false \
    --tuner_type lora \
    --target_modules all-linear \
    --lora_rank 32 \
    --lora_alpha 64 \
    --lora_dropout 0.05 \
    --freeze_vit true \
    --freeze_aligner true \
    --torch_dtype bfloat16 \
    --attn_impl sdpa \
    --enable_thinking false \
    --loss_scale default+ignore_empty_think \
    --max_length "${MAX_LENGTH}" \
    --truncation_strategy delete \
    --packing false \
    --padding_free false \
    --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
    --average_tokens_across_devices true \
    --gradient_checkpointing true \
    --num_train_epochs "${NUM_TRAIN_EPOCHS}" \
    --learning_rate 8e-5 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --weight_decay 0.1 \
    --max_grad_norm 1.0 \
    --eval_strategy steps \
    --eval_steps 50 \
    --save_strategy steps \
    --save_steps 50 \
    --save_total_limit 4 \
    --logging_steps 1 \
    --logging_first_step true \
    --dataset_num_proc 4 \
    --dataloader_num_workers 4 \
    --lazy_tokenize false \
    --seed 42 \
    --data_seed 42 \
    --report_to tensorboard \
    --create_checkpoint_symlink true
