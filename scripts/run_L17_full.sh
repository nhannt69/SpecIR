#!/usr/bin/env bash
# L17: WaFIR-v2 with the spectral token mixer (17.2M params, -52% vs PromptIR) -- the CVPR27 main model.
# Flags are EXACTLY the local/server A/B variant "L17" (ab_efficiency.sh), so subset and full-scale agree.
# Full 3-task protocol, same recipe as the other full runs (150 epochs, effective batch 32, lr 2e-4).
# Env overrides: NUM_GPUS, BS, EPOCHS, NW, SEED, RUN, WB.  Extra train.py args can be appended,
# e.g.  bash scripts/server/run_L17_full.sh --resume_ckpt train_ckpt/L17_full/last.ckpt
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_GPUS=${NUM_GPUS:-1}; BS=${BS:-32}; EPOCHS=${EPOCHS:-150}; NW=${NW:-8}; SEED=${SEED:-0}
RUN=${RUN:-L17_full}; WB=${WB:-wafir-v2}

NCCL_P2P_DISABLE=1 python train.py   --spmoe_layers 3 --spmoe_version 2 --spmoe_replace_dim --spmoe_replace_dim_levels 3 --prompt_size_cap 16 --drop_dead_layers --token_mixer spectral --ffn_expansion 2.0   --de_type denoise_15 denoise_25 denoise_50 derain dehaze   --epochs "$EPOCHS" --batch_size "$BS" --num_gpus "$NUM_GPUS" --num_workers "$NW"   --rain_repeat 120 --val_freq "${VAL_FREQ:-0}" --seed "$SEED" --save_top_k 3 --ckpt_monitor task_avg   --wblogger "$WB" --run_name "$RUN" --ckpt_dir "train_ckpt/$RUN" "$@"
