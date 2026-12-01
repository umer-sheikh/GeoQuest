#!/bin/bash
# Step-mode eval split over N parallel processes (official step loop is sequential), then one
# official scoring pass over the merged checkpoint. Same env vars as eval_step_api.sh, plus N.
MODEL=${MODEL:-MBZUAI/OpenEarthAgent}
BASE_URL=${BASE_URL:-http://localhost:8000/v1}
KEY_ENV=${KEY_ENV:-OPENAI_API_KEY}
TEMP=${TEMP:-0.6}
N=${N:-8}
TAG=${TAG:-$(echo "$MODEL" | tr '/:' '__')}
CKPT=tool_server/tf_eval/results/infer/${TAG}_step_ckpt.jsonl
mkdir -p logs tool_server/tf_eval/results/infer
for k in $(seq 0 $((N-1))); do
  TF_EVAL_SHARD=$k/$N TF_EVAL_SKIP_SCORE=1 python -m tool_server.tf_eval \
    --model openai \
    --model_args pretrained=${MODEL},base_url=${BASE_URL},api_key_env=${KEY_ENV},temperature=${TEMP},max_model_len=8192 \
    --task_name rsagent --task_type step --tool_mode replay --verbosity WARNING \
    --output_path tool_server/tf_eval/results/eval --batch_size 1 \
    --save_to_ckpt rsagent=${CKPT%.jsonl}.shard$k.jsonl \
    --resume_from_ckpt rsagent=${CKPT} > logs/${TAG}_step_shard$k.log 2>&1 &
done
wait
cat ${CKPT%.jsonl}.shard*.jsonl >> ${CKPT} && rm ${CKPT%.jsonl}.shard*.jsonl
MODEL=$MODEL BASE_URL=$BASE_URL KEY_ENV=$KEY_ENV TEMP=$TEMP TAG=$TAG bash scripts/eval/eval_step_api.sh   # all done -> scoring only
