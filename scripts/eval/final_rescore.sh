#!/bin/bash
# Re-run only the official scoring of a finished final_eval.sh run (both modes) from its saved
# predictions: no model server, no generation. Judge verdicts already in logs/scores are reused.
#   bash scripts/eval/final_rescore.sh <tag>
cd "$(dirname "$0")/../.."
TAG=$1; EVAL_PY=${EVAL_PY:-python}
set -a; . ./.env; set +a
export PYTHONNOUSERSITE=1 JUDGE_BACKEND=claude OPENAI_API_KEY=${OPENAI_API_KEY:-EMPTY}
COMMON="MODEL=$TAG BASE_URL=http://localhost:1/v1 TAG=$TAG PATH=$(dirname $EVAL_PY):$PATH"
env $COMMON bash scripts/eval/eval_e2e_replay.sh > logs/final/${TAG}_e2e_rescore.log 2>&1
env $COMMON bash scripts/eval/eval_step_api.sh > logs/final/${TAG}_step_rescore.log 2>&1
cp tool_server/tf_eval/results/eval/${TAG}_replay_ckpt.json tool_server/tf_eval/results/final/${TAG}_e2e.json
cp tool_server/tf_eval/results/eval/${TAG}_step_ckpt.json tool_server/tf_eval/results/final/${TAG}_step.json
echo "rescored $TAG"
