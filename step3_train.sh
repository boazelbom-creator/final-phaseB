#!/usr/bin/env bash
# STEP 3 — Train the manga-style LoRA locally (kohya sd-scripts, SD 1.5 @ 512).
# All output goes under output/. Training messages are tee'd to output/logs/train_log.txt.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="$HERE/train_venv"
OUT="$HERE/output"
BASE_MODEL="$HERE/models/v1-5-pruned-emaonly.safetensors"

mkdir -p "$OUT/lora/checkpoints" "$OUT/logs/tensorboard" "$OUT/config"

"$VENV/bin/accelerate" launch --num_cpu_threads_per_process 2 \
  "$HERE/sd-scripts/train_network.py" \
  --pretrained_model_name_or_path "$BASE_MODEL" \
  --train_data_dir "$HERE/dataset/img" \
  --output_dir "$OUT/lora" \
  --output_name mngstyle_v1 \
  --resolution 512,512 \
  --network_module networks.lora \
  --network_dim 64 --network_alpha 64 \
  --train_batch_size 2 --gradient_accumulation_steps 2 \
  --max_train_epochs 10 \
  --learning_rate 2e-4 --unet_lr 2e-4 --text_encoder_lr 1e-4 \
  --lr_scheduler cosine \
  --optimizer_type AdamW8bit \
  --mixed_precision bf16 --save_precision fp16 \
  --gradient_checkpointing \
  --cache_latents --cache_latents_to_disk \
  --sdpa \
  --caption_extension .txt \
  --keep_tokens 1 --shuffle_caption \
  --clip_skip 1 \
  --noise_offset 0.05 \
  --save_every_n_epochs 1 --save_model_as safetensors \
  --seed 42 \
  --logging_dir "$OUT/logs/tensorboard" --log_with tensorboard \
  --sample_every_n_epochs 1 --sample_prompts "$HERE/config/sample_prompts.txt" --sample_sampler euler_a \
  --max_data_loader_n_workers 2 --persistent_data_loader_workers \
  2>&1 | tee "$OUT/logs/train_log.txt"
