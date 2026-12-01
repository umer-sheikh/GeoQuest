#!/bin/bash
# FINAL evaluation protocol, both official modes for one model:
#   tools  : replay cache (--tool_mode replay); on a cache miss the real Calculator and Solver
#            tools run (calc_exec.py / solver_exec.py); other tools' misses are tool errors
#   judge  : Claude (JUDGE_BACKEND=claude, claude-sonnet-5-5, effort low) for Ans. and Summ.
#   modes  : e2e (scripts/eval/eval_e2e_replay.sh) and step (scripts/eval/run_step_sharded.sh)
#
#   bash scripts/eval/final_eval.sh <model path or HF id> <tag>
#
# env: VLLM_PY   python with vLLM          (default: python; env "vllm": vLLM 0.13 for OpenEarthAgent-4B, env "qwen35" for Qwen3.5)
#      SERVE_ARGS extra vLLM serve args    (default: the rope_theta override OpenEarthAgent needs)
#      EVAL_PY   python of the harness env (default: python; env "harness")
#      PORT (8000), BATCH (32 e2e samples in parallel), STEP_N (8 step shards), TEMP (0.6)
#      ANTHROPIC_API_KEY is read from .env
set -e
cd "$(dirname "$0")/../.."
MODEL_PATH=$1; TAG=$2
[ -n "$MODEL_PATH" ] && [ -n "$TAG" ] || { echo "usage: $0 <model> <tag>"; exit 1; }
PORT=${PORT:-8000}
VLLM_PY=${VLLM_PY:-python}
SERVE_ARGS=${SERVE_ARGS:-'--hf-overrides {"rope_theta":5000000}'}
EVAL_PY=${EVAL_PY:-python}
export PYTHONNOUSERSITE=1 VLLM_USE_FLASHINFER_SAMPLER=0
set -a; . ./.env; set +a
export JUDGE_BACKEND=claude OPENAI_API_KEY=${OPENAI_API_KEY:-EMPTY}
mkdir -p logs/final tool_server/tf_eval/results/final

$VLLM_PY -m vllm.entrypoints.cli.main serve "$MODEL_PATH" --served-model-name "$TAG" --port $PORT \
  --max-model-len 8192 --gpu-memory-utilization 0.82 $SERVE_ARGS > logs/final/${TAG}_vllm.log 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
until curl -sf localhost:$PORT/health >/dev/null; do
  kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM failed, see logs/final/${TAG}_vllm.log"; exit 1; }
  sleep 5
done

COMMON="MODEL=$TAG BASE_URL=http://localhost:$PORT/v1 TAG=$TAG TEMP=${TEMP:-0.6} PATH=$(dirname $EVAL_PY):$PATH"
env $COMMON BATCH=${BATCH:-32} bash scripts/eval/eval_e2e_replay.sh > logs/final/${TAG}_e2e.log 2>&1
if [ "${STEP:-1}" = 1 ]; then   # STEP=0: end-to-end only
  env $COMMON N=${STEP_N:-8} bash scripts/eval/run_step_sharded.sh > logs/final/${TAG}_step.log 2>&1
fi
$EVAL_PY scripts/eval/replay_stats.py tool_server/tf_eval/results/infer/${TAG}_replay_ckpt.jsonl \
  > tool_server/tf_eval/results/final/${TAG}_replay_stats.txt
cp tool_server/tf_eval/results/eval/${TAG}_replay_ckpt.json tool_server/tf_eval/results/final/${TAG}_e2e.json
[ "${STEP:-1}" = 1 ] && cp tool_server/tf_eval/results/eval/${TAG}_step_ckpt.json tool_server/tf_eval/results/final/${TAG}_step.json
echo "done $TAG"
