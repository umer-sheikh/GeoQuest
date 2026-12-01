#!/bin/bash
# GeoQuest continued SFT + final-protocol evaluation, one preset per run of the report (Tables 3, 4, 15).
# Every run continues from Exp-8 (Qwen3.5-9B + LoRA SFT on train) with LoRA r64 / alpha 128, lr 1e-4.
#
#   bash scripts/geoquest/run_sft.sh <run>
#
#   run        data (geoquest.build)                                         recipe            Ans.
#   gq1        3.5k diverse train + 3.5k run1 traces                         2 ep, harness obs 66.54
#   gq2        3.5k train + 300 easy + all hard run1 traces (probe needed)    2 ep, harness obs 66.33
#   gq3        3.5k train + 3.5k run1 traces                                 1 ep              64.90
#   gq_cd      2.5k train + all 2-image train + cd1 + 2-image run1 traces    1 ep, image list  64.31
#   final      3.5k train + all 2-image train + cd1 + tc1 (>= 3 tools)       1 ep, image list  66.97
#   final_2    flow-matched train anchor (4,084) + tf1 + tc1 (filtered)      1 ep, image list  69.47
#   final_3    flow-matched train anchor (4,084) + tf2 + tc1 (filtered)      1 ep, image list  68.52
#   real_only  flow-matched train anchor (4,084), no GeoQuest traces         1 ep, image list  71.17
#   control    no training: evaluate Exp-8 with the image list                                  70.90
#
# env: PY       python of the training env (torch + transformers 5 + peft + vLLM 0.25)
#      BASE     Exp-8 model (default models/OpenEarthAgent-qwen35-9b, from scripts/train/run_qwen35_sft.sh 9b)
#      STEP=0   end-to-end evaluation only (skip step-by-step mode)
#      BIG_DIR  optional directory for model weights / checkpoints (symlinked into models/, checkpoints/)
#      BUILD_ONLY=1  only write data/geoquest/sft/<name>.json
cd "$(dirname "$0")/../.."
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN=$1
PY=${PY:-python}
BASE=${BASE:-models/OpenEarthAgent-qwen35-9b}
G=data/geoquest
EPOCHS=1; IMAGE_LIST=1
case $RUN in
  gq1)       NAME=geoquest1;   EPOCHS=2; IMAGE_LIST=0; BUILD="--run $G/run1 --n_train 3500" ;;
  gq2)       NAME=geoquest2;   EPOCHS=2; IMAGE_LIST=0
             BUILD="--run $G/run1 --n_train 3500 --ref exp8_qwen35_9b --hard_by flow --n_easy 300 --n_hard 3500" ;;
  gq3)       NAME=geoquest3;   IMAGE_LIST=0; BUILD="--run $G/run1 --n_train 3500 --raw_obs" ;;
  gq_cd)     NAME=geoquest_cd
             BUILD="--run $G/cd1 $G/run1:IMG2 --no_recovery --n_train 2500 --train_all_2img --raw_obs --image_list" ;;
  final)     NAME=geoquest_final
             BUILD="--run $G/cd1 $G/tc1 --no_recovery --min_tools 3 --max_images 1 --n_train 3500 --train_all_2img --raw_obs --image_list" ;;
  final_2)   NAME=geoquest_final_2
             BUILD="--run $G/tf1 $G/tc1 --filter_old --max_images 1 --train_flow_match 2500 --n_gis 1000 --dup_2img 2 --raw_obs --image_list" ;;
  final_3)   NAME=geoquest_final_3
             BUILD="--run $G/tf2 $G/tc1 --filter_old --no_box_area --max_images 1 --train_flow_match 2500 --n_gis 1000 --dup_2img 2 --raw_obs --image_list" ;;
  real_only) NAME=flowmatch_trainonly
             BUILD="--run none --train_flow_match 2500 --n_gis 1000 --dup_2img 2 --raw_obs --image_list" ;;
  control)   NAME=exp8_imglist ;;
  *) sed -n '2,20p' "$0"; exit 1 ;;
esac
OUT=models/OpenEarthAgent-${NAME}-qwen35-9b
CKPT=checkpoints/sft/${NAME}_lora
mkdir -p logs/geoquest checkpoints/sft models
set -x

if [ "$RUN" = control ]; then
  OUT=$BASE
else
  $PY -m geoquest.build $BUILD --name $NAME || exit 1
  [ -n "$BUILD_ONLY" ] && exit 0
  if [ -n "$BIG_DIR" ]; then                    # large files on another disk, symlinked
    for d in $OUT $CKPT; do
      [ -e $d ] && [ ! -L $d ] && { echo "$d exists and is not a symlink"; exit 1; }
      mkdir -p $BIG_DIR/$(basename $d); ln -sfn $BIG_DIR/$(basename $d) $d
    done
  fi
  $PY scripts/train/train_qwen35_sft.py --model $BASE --data $G/sft/${NAME}.json \
    --rank 64 --lr 1e-4 --epochs $EPOCHS --out $CKPT --final $OUT \
    >> logs/geoquest/sft_${NAME}.log 2>&1 || { echo "training failed, see logs/geoquest/sft_${NAME}.log"; exit 1; }
  rm -rf $CKPT/checkpoint-*                     # keep adapter_final only
fi

[ "$IMAGE_LIST" = 1 ] && export OEA_IMAGE_LIST=1    # same "Images: img_1[, img_2]" line as in training
export VLLM_PY=${VLLM_PY:-$PY} SERVE_ARGS='--limit-mm-per-prompt {"image":0,"video":0}'
bash scripts/eval/final_eval.sh $OUT final_${NAME} > logs/geoquest/eval_${NAME}.log 2>&1
echo "done $NAME: tool_server/tf_eval/results/final/final_${NAME}_e2e.json"
