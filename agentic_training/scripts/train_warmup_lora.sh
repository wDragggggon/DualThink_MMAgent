#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MODEL_PATH="${MODEL_PATH:-/home/wenlong/.cache/modelscope/hub/models/Qwen/Qwen3___5-4B}"
TRAIN_DATA="${TRAIN_DATA:-${PROJECT_ROOT}/agentic_training/data/warmup/train.jsonl}"
VALID_DATA="${VALID_DATA:-${PROJECT_ROOT}/agentic_training/data/warmup/valid.jsonl}"

BATCH_SIZE="${BATCH_SIZE:-1}"
WORLD_SIZE="${NPROC_PER_NODE:-2}"
TARGET_GLOBAL_BATCH="${TARGET_GLOBAL_BATCH:-16}"
MAX_LENGTH="${MAX_LENGTH:-4352}"

if (( TARGET_GLOBAL_BATCH % (BATCH_SIZE * WORLD_SIZE) != 0 )); then
  echo "TARGET_GLOBAL_BATCH must be divisible by BATCH_SIZE * NPROC_PER_NODE" >&2
  exit 2
fi

GRAD_ACCUM="${GRAD_ACCUM:-$((TARGET_GLOBAL_BATCH / (BATCH_SIZE * WORLD_SIZE)))}"
RUN_NAME="${RUN_NAME:-qwen35_4b_protocol_warmup_r32_bs${BATCH_SIZE}}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/agentic_training/work/training_runs/${RUN_NAME}}"
SWANLAB_PROJECT="${SWANLAB_PROJECT:-DualThink_MMAgent}"
SWANLAB_EXP_NAME="${SWANLAB_EXP_NAME:-${RUN_NAME}}"
SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
SWANLAB_WORKSPACE="${SWANLAB_WORKSPACE:-}"

SWANLAB_ARGS=(
  --report_to tensorboard swanlab
  --swanlab_project "${SWANLAB_PROJECT}"
  --swanlab_exp_name "${SWANLAB_EXP_NAME}"
  --swanlab_mode "${SWANLAB_MODE}"
)
if [[ -n "${SWANLAB_WORKSPACE}" ]]; then
  SWANLAB_ARGS+=(--swanlab_workspace "${SWANLAB_WORKSPACE}")
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NPROC_PER_NODE="${WORLD_SIZE}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

mkdir -p "${OUTPUT_DIR}"

echo "[train] model=${MODEL_PATH}"
echo "[train] train_data=${TRAIN_DATA}"
echo "[train] valid_data=${VALID_DATA}"
echo "[train] output_dir=${OUTPUT_DIR}"
echo "[train] gpu_count=${WORLD_SIZE} batch_per_gpu=${BATCH_SIZE} grad_accum=${GRAD_ACCUM} effective_global_batch=$((WORLD_SIZE * BATCH_SIZE * GRAD_ACCUM))"
echo "[train] max_length=${MAX_LENGTH}"
echo "[train] swanlab_project=${SWANLAB_PROJECT} swanlab_exp_name=${SWANLAB_EXP_NAME} swanlab_mode=${SWANLAB_MODE}"

python -m torch.distributed.run \
  --standalone \
  --nproc_per_node "${WORLD_SIZE}" \
  "${SCRIPT_DIR}/swift_sft_qwen35_compat.py" \
  --model "${MODEL_PATH}" \
  --dataset "${TRAIN_DATA}" \
  --val_dataset "${VALID_DATA}" \
  --split_dataset_ratio 0 \
  --tuner_type lora \
  --target_modules all-linear \
  --lora_rank 32 \
  --lora_alpha 64 \
  --lora_dropout 0.05 \
  --freeze_vit true \
  --freeze_aligner true \
  --torch_dtype bfloat16 \
  --attn_impl sdpa \
  --max_length "${MAX_LENGTH}" \
  --packing false \
  --padding_free false \
  --loss_scale default \
  --acc_strategy seq \
  --add_non_thinking_prefix false \
  --per_device_train_batch_size "${BATCH_SIZE}" \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  --gradient_checkpointing true \
  --learning_rate 1e-4 \
  --num_train_epochs 3 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --max_grad_norm 1.0 \
  --eval_strategy steps \
  --eval_steps 50 \
  --save_strategy steps \
  --save_steps 50 \
  --save_total_limit 3 \
  --load_best_model_at_end true \
  --metric_for_best_model loss \
  --greater_is_better false \
  --logging_steps 5 \
  --dataset_num_proc 8 \
  --dataloader_num_workers 4 \
  --ddp_find_unused_parameters false \
  "${SWANLAB_ARGS[@]}" \
  --seed 42 \
  --data_seed 42 \
  --add_version false \
  --create_checkpoint_symlink true \
  --output_dir "${OUTPUT_DIR}" \
  --run_name "${RUN_NAME}"
