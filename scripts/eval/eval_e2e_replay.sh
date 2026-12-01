#!/bin/bash
# End-to-end eval with tools replayed from data/test.json (tool_mode=replay): no tool servers,
# no tool dependencies, no images/GeoPackages. The model is reached through any OpenAI-compatible API.
#
#   MODEL     model name served by the endpoint            (default: MBZUAI/OpenEarthAgent)
#   BASE_URL  OpenAI-compatible endpoint                    (default: local vLLM, http://localhost:8000/v1)
#   KEY_ENV   env var holding the endpoint's API key        (default: OPENAI_API_KEY; not needed for local vLLM)
#   TEMP      sampling temperature                          (default: 0.6, as in the official vllm_models adapter)
#   BATCH     concurrent samples                            (default: 16)
#   TAG       name used for checkpoint / result files       (default: derived from MODEL)
#   RSAGENT_NUM_SAMPLE  evaluate only the first N samples   (default: all 1169)
#   Answer judge: JUDGE_BACKEND=claude (default, claude-sonnet-5-5, ANTHROPIC_API_KEY) or openai (official gpt-4o-mini;
#                 JUDGE_API_KEY / JUDGE_BASE_URL / JUDGE_MODEL)
MODEL=${MODEL:-MBZUAI/OpenEarthAgent}
BASE_URL=${BASE_URL:-http://localhost:8000/v1}
KEY_ENV=${KEY_ENV:-OPENAI_API_KEY}
TEMP=${TEMP:-0.6}
BATCH=${BATCH:-16}
TAG=${TAG:-$(echo "$MODEL" | tr '/:' '__')}
CKPT=tool_server/tf_eval/results/infer/${TAG}_replay_ckpt.jsonl
mkdir -p logs tool_server/tf_eval/results/infer tool_server/tf_eval/results/eval

python -m tool_server.tf_eval \
  --model openai \
  --model_args pretrained=${MODEL},base_url=${BASE_URL},api_key_env=${KEY_ENV},temperature=${TEMP},max_model_len=8192 \
  --task_name rsagent \
  --task_type e2e \
  --tool_mode replay \
  --verbosity INFO \
  --output_path tool_server/tf_eval/results/eval \
  --batch_size ${BATCH} \
  --max_rounds 15 \
  --save_to_ckpt rsagent=${CKPT} \
  --resume_from_ckpt rsagent=${CKPT}
