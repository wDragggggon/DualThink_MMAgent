#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="${CONFIG:-${ROOT_DIR}/agentic_training/pgrt/configs/cycle_v1.json}"
FOLD_ID="${FOLD_ID:-fold_01}"
TRAIN_DATA="${TRAIN_DATA:-}"
INITIAL_CHECKPOINT="${INITIAL_CHECKPOINT:-${ROOT_DIR}/agentic_training/artifacts/protocol_warmup_v1_qwen35_4b_lora_retry1/checkpoint-250}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/agentic_training/artifacts/pgrt_cycle_v1/${FOLD_ID}}"
SWIFT_ENV="${SWIFT_ENV:-/home/wenlong/miniforge3-clean/envs/swift-vllm}"
PYTHON_BIN="${PYTHON_BIN:-${SWIFT_ENV}/bin/python}"
MODEL_DIR="${MODEL_DIR:-/home/wenlong/.cache/modelscope/hub/models/Qwen/Qwen3___5-4B}"
SWIFT_ENTRY="${ROOT_DIR}/agentic_training/scripts/swift_qwen35_sft_entry.py"

FORMAL_ENABLED="$(${PYTHON_BIN} -c 'import json,sys; print(str(bool(json.load(open(sys.argv[1]))["formal_training_enabled"])).lower())' "${CONFIG}")"
echo "PGRT fold: ${FOLD_ID}"
echo "Initial checkpoint: ${INITIAL_CHECKPOINT}"
echo "Training data: ${TRAIN_DATA:-<not supplied>}"
echo "Output: ${OUTPUT_DIR}"
echo "Loss: token-level causal cross-entropy on Assistant output tokens only"

if [[ "${PGRT_EXECUTE_TRAINING:-0}" != "1" ]]; then
    echo "DRY RUN: set PGRT_EXECUTE_TRAINING=1 only after the gray gates pass."
    exit 0
fi
if [[ "${FORMAL_ENABLED}" != "true" ]]; then
    echo "Formal training is disabled in ${CONFIG}." >&2
    exit 3
fi
for path in "${PYTHON_BIN}" "${MODEL_DIR}" "${INITIAL_CHECKPOINT}" "${TRAIN_DATA}" "${SWIFT_ENTRY}"; do
    if [[ ! -e "${path}" ]]; then
        echo "Required path does not exist: ${path}" >&2
        exit 2
    fi
done

mkdir -p "${OUTPUT_DIR}"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

exec "${PYTHON_BIN}" -m torch.distributed.run --standalone --nnodes 1 --nproc_per_node 2 \
    "${SWIFT_ENTRY}" \
    --model "${MODEL_DIR}" \
    --template qwen3_5 \
    --dataset "${TRAIN_DATA}" \
    --split_dataset_ratio 0 \
    --output_dir "${OUTPUT_DIR}" \
    --add_version false \
    --resume_from_checkpoint "${INITIAL_CHECKPOINT}" \
    --resume_only_model true \
    --tuner_type lora \
    --target_modules all-linear \
    --lora_rank 32 --lora_alpha 64 --lora_dropout 0.05 \
    --freeze_vit true --freeze_aligner true \
    --torch_dtype bfloat16 --attn_impl sdpa --enable_thinking false \
    --loss_scale default+ignore_empty_think \
    --max_length 4096 --truncation_strategy delete \
    --packing false --padding_free false \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --average_tokens_across_devices true \
    --gradient_checkpointing true \
    --num_train_epochs 1 \
    --learning_rate 3e-5 --lr_scheduler_type cosine --warmup_ratio 0.05 \
    --weight_decay 0.1 --max_grad_norm 1.0 \
    --eval_strategy no --save_strategy epoch --save_total_limit 2 \
    --logging_steps 1 --dataset_num_proc 4 --dataloader_num_workers 4 \
    --seed 42 --data_seed 42 --report_to tensorboard --create_checkpoint_symlink true
