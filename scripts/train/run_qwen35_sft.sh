#!/bin/bash
# Backbone ablation: SFT Qwen3.5 on the official OpenEarthAgent training data (data/train.json,
# 14,538 samples), same data, prompt, loss masking and chat template as the original OpenEarthAgent 4B.
#   bash scripts/train/run_qwen35_sft.sh 9b   # Qwen3.5-9B, LoRA r64/alpha 128, lr 1e-4, 1 epoch  -> models/OpenEarthAgent-qwen35-9b
#   bash scripts/train/run_qwen35_sft.sh 4b   # Qwen3.5-4B, full fine-tune, lr 2e-5, 1 epoch,
#                                             # tied embedding + vision tower frozen (fits 32 GB)  -> models/OpenEarthAgent-qwen35-4b
# Both: effective batch 16, max length 4096, cosine, warmup 5 %, seed 42; one 32 GB GPU.
# Env: conda env qwen35 (torch 2.11, transformers 5.22, peft 0.21). Base weights in models/Qwen3.5-{4B,9B}.
cd "$(dirname "$0")/../.."
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-python}   # env "qwen35"
mkdir -p logs/sft
case $1 in
  9b) $PY scripts/train/train_qwen35_sft.py --model models/Qwen3.5-9B --rank 64 --lr 1e-4 --epochs 1 \
        --out checkpoints/sft/qwen35_9b_lora --final models/OpenEarthAgent-qwen35-9b > logs/sft/qwen35_9b.log 2>&1 ;;
  4b) $PY scripts/train/train_qwen35_sft.py --full --freeze_embed --model models/Qwen3.5-4B --lr 2e-5 --epochs 1 \
        --out checkpoints/sft/qwen35_4b_full --final models/OpenEarthAgent-qwen35-4b > logs/sft/qwen35_4b.log 2>&1 ;;
  *) echo "usage: $0 4b|9b"; exit 1 ;;
esac
