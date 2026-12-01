#!/bin/bash
# Multi-turn GRPO from OpenEarthAgent-4B in the replay environment (one GPU, ~2 h per run), Section 4 / App. C.
# Env "vllm" (vLLM 0.13 + peft + anthropic); ANTHROPIC_API_KEY in .env.
#   bash rl/run_grpo.sh exp1|exp2|exp3
# The GRPO runs used the earlier replay protocol (restricted arithmetic on a Calculator miss, no Solver
# execution), so they are compared with their own SFT baseline (Ans. 65.64). Evaluate a run with
#   python rl/merge_adapter.py checkpoints/rl/exp1/final models/OpenEarthAgent-grpo-exp1
#   REPLAY_CALC_MODE=arith REPLAY_SOLVER_EXEC=0 VLLM_PY=... EVAL_PY=... \
#     bash scripts/eval/final_eval.sh models/OpenEarthAgent-grpo-exp1 grpo_exp1
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export REPLAY_CALC_MODE=arith REPLAY_SOLVER_EXEC=0   # earlier replay protocol (see above)
PY=${PY:-python}
mkdir -p logs/rl
case $1 in
  # Exp-1: 300 stratified train prompts, answer-only reward, Sonnet judge
  exp1) JUDGE_MODEL=claude-sonnet-5-5 $PY rl/grpo_train.py --data rl/prompts/exp1_train300.json --out checkpoints/rl/exp1 ;;
  # Exp-2: 273 frontier prompts (the SFT policy solves them 1-7 of 8 times), Haiku judge
  exp2) JUDGE_MODEL=claude-haiku-5-5 $PY rl/grpo_train.py --data rl/prompts/exp2_train273.json --out checkpoints/rl/exp2 ;;
  # Exp-3: paraphrased perception prompts + 12.5% generation quota + cache-hit reward + KL to the SFT model
  exp3) JUDGE_MODEL=claude-haiku-5-5 $PY rl/grpo_train.py --data rl/prompts/exp3_train300.json --out checkpoints/rl/exp3 \
          --hit_coef 0.2 --hit_gate 0.5 --kl_coef 0.02 ;;
  *) sed -n '2,10p' "$0"; exit 1 ;;
esac 2>&1 | tee logs/rl/$1.log
