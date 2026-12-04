#!/usr/bin/env bash
# L17 (WaFIR, CVPR27 model) on the FIVE-degradation all-in-one protocol of IDR / AdaIR / MoCE-IR:
# denoise (sigma 15/25/50, BSD400+WED), derain (Rain100L x120), dehaze (RESIDE), deblur (GoPro x5), low-light (LOL x20).
# Same flags and recipe as run_L17_full.sh (150 epochs, effective batch 32, lr 2e-4, no test-set validation).
# Data (AdaIR layout, override with DEBLUR_DIR / ENHANCE_DIR):
#   data/Train/Deblur/blur/*.png + data/Train/Deblur/sharp/*.png   (or the original GOPR*/blur + GOPR*/sharp tree)
#   data/Train/Enhance/low/*.png + data/Train/Enhance/gt/*.png     (or the original LOL our485/low + our485/high)
# Examples:
#   CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 BS=16 nohup bash scripts/server/run_L17_5d.sh > L17_5d_$(date +%Y%m%d_%H%M).log 2>&1 &
#   ... --resume_ckpt train_ckpt/L17_5d/last.ckpt          (resume in the next session)
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_GPUS=${NUM_GPUS:-1}; BS=${BS:-32}; EPOCHS=${EPOCHS:-150}; NW=${NW:-8}; SEED=${SEED:-0}
RUN=${RUN:-L17_5d}; WB=${WB:-wafir-v2}
DEBLUR_DIR=${DEBLUR_DIR:-data/Train/Deblur/}; ENHANCE_DIR=${ENHANCE_DIR:-data/Train/Enhance/}
[ -d "$DEBLUR_DIR" ]  || { echo "ERROR: GoPro train dir not found: $DEBLUR_DIR (set DEBLUR_DIR)" >&2; exit 1; }
[ -d "$ENHANCE_DIR" ] || { echo "ERROR: LOL train dir not found: $ENHANCE_DIR (set ENHANCE_DIR)" >&2; exit 1; }

NCCL_P2P_DISABLE=1 python train.py   --spmoe_layers 3 --spmoe_version 2 --spmoe_replace_dim --spmoe_replace_dim_levels 3 --prompt_size_cap 16 --drop_dead_layers --token_mixer spectral --ffn_expansion 2.0   --de_type denoise_15 denoise_25 denoise_50 derain dehaze deblur enhance   --deblur_dir "$DEBLUR_DIR" --enhance_dir "$ENHANCE_DIR" --deblur_repeat 5 --enhance_repeat 20   --epochs "$EPOCHS" --batch_size "$BS" --num_gpus "$NUM_GPUS" --num_workers "$NW"   --rain_repeat 120 --val_freq "${VAL_FREQ:-0}" --seed "$SEED" --save_top_k 3 --ckpt_monitor task_avg   --wblogger "$WB" --run_name "$RUN" --ckpt_dir "train_ckpt/$RUN" "$@"
