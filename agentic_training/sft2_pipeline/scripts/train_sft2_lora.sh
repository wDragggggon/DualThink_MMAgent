#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
MODEL_PATH="${MODEL_PATH:-/home/wenlong/.cache/modelscope/hub/models/Qwen/Qwen3___5-4B}"
PYTHON="${PYTHON:-/home/wenlong/miniforge3-clean/envs/swift-vllm/bin/python}"
ADAPTER_PATH="${ADAPTER_PATH:-$PROJECT_ROOT/agentic_training/checkpoints/sft1-cold-start-150}"
TRAIN_DATA="${TRAIN_DATA:-$PROJECT_ROOT/agentic_training/sft2_pipeline/data/dataset/messages/train.jsonl}"
VALID_DATA="${VALID_DATA:-$PROJECT_ROOT/agentic_training/sft2_pipeline/data/dataset/messages/valid.jsonl}"
RUN_NAME="${RUN_NAME:-qwen35_4b_sft2_500tasks_r32_swanlab}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/agentic_training/artifacts/$RUN_NAME}"
BATCH_SIZE="${BATCH_SIZE:-1}"
WORLD_SIZE="${NPROC_PER_NODE:-2}"
TARGET_GLOBAL_BATCH="${TARGET_GLOBAL_BATCH:-16}"
MAX_LENGTH="${MAX_LENGTH:-4352}"
GRAD_ACCUM=$((TARGET_GLOBAL_BATCH / (BATCH_SIZE * WORLD_SIZE)))

[[ -s "$TRAIN_DATA" && -s "$VALID_DATA" ]] || { echo "SFT-2 dataset is missing" >&2; exit 2; }
mkdir -p "$OUTPUT_DIR"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NPROC_PER_NODE="$WORLD_SIZE"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node "$WORLD_SIZE" \
  "$PROJECT_ROOT/agentic_training/scripts/swift_sft_qwen35_compat.py" \
  --model "$MODEL_PATH" \
  --adapters "$ADAPTER_PATH" \
  --load_args false \
  --dataset "$TRAIN_DATA" \
  --val_dataset "$VALID_DATA" \
  --split_dataset_ratio 0 \
  --tuner_type lora \
  --freeze_vit true --freeze_aligner true \
  --torch_dtype bfloat16 --attn_impl sdpa \
  --max_length "$MAX_LENGTH" --packing false --padding_free false \
  --loss_scale default --acc_strategy seq --add_non_thinking_prefix false \
  --per_device_train_batch_size "$BATCH_SIZE" \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --gradient_checkpointing true \
  --learning_rate 2e-5 \
  --num_train_epochs 2 \
  --lr_scheduler_type cosine --warmup_ratio 0.03 \
  --weight_decay 0.01 --max_grad_norm 1.0 \
  --eval_strategy steps --eval_steps 100 \
  --save_strategy steps --save_steps 100 --save_total_limit 3 \
  --load_best_model_at_end true --metric_for_best_model loss --greater_is_better false \
  --logging_steps 5 --dataset_num_proc 8 --dataloader_num_workers 4 \
  --ddp_find_unused_parameters false \
  --report_to tensorboard swanlab \
  --swanlab_project DualThink_MMAgent \
  --swanlab_exp_name "$RUN_NAME" \
  --swanlab_mode cloud \
  --seed 42 --data_seed 42 --add_version false --create_checkpoint_symlink true \
  --output_dir "$OUTPUT_DIR" --run_name "$RUN_NAME"
