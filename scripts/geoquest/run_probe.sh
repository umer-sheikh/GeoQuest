#!/bin/bash
# L. Difficulty probe: reference model answers every GeoQuest query in the official harness (e2e, replay
# from the GeoQuest trace itself), N runs at temperature 0.6. Then score with geoquest.probe.
#   bash scripts/geoquest/run_probe.sh <model path> <tag> <run_dir> [N=1] [PORT=8001]
set -e
cd "$(dirname "$0")/../.."
MODEL=$1; TAG=$2; RUN=$3; N=${4:-1}; PORT=${PORT:-8001}
VLLM_PY=${VLLM_PY:-python}
EVAL_PY=${EVAL_PY:-python}
export PYTHONNOUSERSITE=1 VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1
set -a; . ./.env; set +a
export JUDGE_BACKEND=claude JUDGE_MODEL=claude-haiku-5-5 OPENAI_API_KEY=${OPENAI_API_KEY:-EMPTY}
mkdir -p logs/geoquest
python3 -m geoquest.probe export --run $RUN
NS=$(python3 -c "import json;print(len(json.load(open('$RUN/probe_replay.json'))))")
$VLLM_PY -m vllm.entrypoints.cli.main serve "$MODEL" --served-model-name "$TAG" --port $PORT \
  --max-model-len 8192 --gpu-memory-utilization 0.82 --limit-mm-per-prompt '{"image":0,"video":0}' \
  > logs/geoquest/probe_${TAG}_vllm.log 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
until curl -sf localhost:$PORT/health >/dev/null; do
  kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM failed"; exit 1; }
  sleep 5
done
for r in $(seq 1 $N); do
  env MODEL=$TAG BASE_URL=http://localhost:$PORT/v1 TAG=probe_${TAG}_r$r TEMP=0.6 BATCH=48 \
      RSAGENT_DATASET=$RUN/probe_replay.json RSAGENT_NUM_SAMPLE=$NS PATH=$(dirname $EVAL_PY):$PATH \
      bash scripts/eval/eval_e2e_replay.sh > logs/geoquest/probe_${TAG}_r$r.log 2>&1
done
python3 -m geoquest.probe score --run $RUN --tag $TAG
echo "probe done $TAG"
