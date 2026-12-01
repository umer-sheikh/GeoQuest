#!/bin/bash
# Step-by-step eval (tool-agnostic: reference history in, next action scored) with any model behind
# an OpenAI-compatible API. Same env vars as eval_e2e_replay.sh. No tools are used in this mode.
MODEL=${MODEL:-MBZUAI/OpenEarthAgent}
BASE_URL=${BASE_URL:-http://localhost:8000/v1}
KEY_ENV=${KEY_ENV:-OPENAI_API_KEY}
TEMP=${TEMP:-0.6}
TAG=${TAG:-$(echo "$MODEL" | tr '/:' '__')}
CKPT=tool_server/tf_eval/results/infer/${TAG}_step_ckpt.jsonl
mkdir -p logs tool_server/tf_eval/results/infer tool_server/tf_eval/results/eval

python -m tool_server.tf_eval \
  --model openai \
  --model_args pretrained=${MODEL},base_url=${BASE_URL},api_key_env=${KEY_ENV},temperature=${TEMP},max_model_len=8192 \
  --task_name rsagent \
  --task_type step \
  --tool_mode replay \
  --verbosity INFO \
  --output_path tool_server/tf_eval/results/eval \
  --batch_size 1 \
  --save_to_ckpt rsagent=${CKPT} \
  --resume_from_ckpt rsagent=${CKPT}
