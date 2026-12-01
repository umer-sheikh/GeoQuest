# Evaluation protocol (§3 and App. A–B of the report)

We evaluate with the official OpenEarthAgent harness (`tool_server/tf_eval`) and its metric code
(`tasks/rsagent/task.py:evaluate_function`). Prompts, action parsing, decoding (temperature 0.6, 256 tokens
per turn, 15 rounds, 8,192-token context) and metric definitions are unchanged. Two things change: how tool
calls are answered and which model judges the final answer.

| Part | Official benchmark | Final protocol | Why |
|---|---|---|---|
| Tool execution | live tool servers (GPU models, OSM/GEE APIs, QGIS, paid search) | **replay**: each call is answered from the same sample's reference trajectory (`--tool_mode replay`) | live tools disagree with the recorded observations even with gold arguments (TextToBbox runs in 95.7% of calls but matches the reference in 16.8%; 52 of 396 runnable traces match at every call), and they are too slow and fragile for RL on one GPU |
| Calculator / Solver on a miss | — | **executed** with the official worker code in a sandboxed `python -I` process | both are pure functions of their arguments; other misses return the ordinary failed-call message |
| Answer judge (Ans., Summ.) | gpt-4o-mini | **Claude Sonnet 5.5** (effort low), official `EVAL_PROMPT`, score read from the `"Score"` field | gpt-4o-mini scored 154 correct answers as wrong on identical predictions (145 GIS, 118 beginning with "None") |

Replay is neither an upper nor a lower bound on live performance: it removes perception noise on
reference-compatible paths but rejects valid alternative calls. We treat it as a controlled,
reference-conditioned proxy and always report how calls were answered (`<tag>_replay_stats.txt`).

## Replay environment

`tool_server/tool_workers/cache_manager/replay_cache_manager.py` (`SampleReplay`, `ReplayCacheManager`).
A call is served when it matches a recorded call of the same sample:

| Rule | Tools | A call is served when … |
|---|---|---|
| key | AddPoisLayer, ComputeDistance, AddIndexLayer, ComputeIndexChange, TextToBbox, CountGivenObject, SegmentObjectPixels | normalised key arguments are equal (case, spacing, number format, defaults; layer names mapped through the names the model chose) |
| fuzzy | GetAreaBoundary, ChangeDetection, GoogleSearch, RegionAttributeDescription | best recorded text has similarity ≥ 0.6 (bbox / buffer / k must be equal) |
| any | ObjectDetection, OCR, ImageDescription, GetBboxFromGeotiff, DrawBox, AddText, Plot, DisplayOn*, ShowIndexLayer | always (the recorded output does not depend on the arguments) |
| exec | Calculator | same expression or same value; otherwise the official `safe_eval` (math module, no builtins, 2 s timeout) — `calc_exec.py` |
| exec | Solver | same code; otherwise the official worker (sympy, `str(solution())`, 20 s timeout) — `solver_exec.py` |

Dependencies are enforced as in the live tools (a boundary before POI or index layers, layers before
distances). Switches: `REPLAY_CALC_MODE=tool|arith|off` (default `tool`; `arith` is the restricted
arithmetic evaluator of the earlier protocol used for GRPO) and `REPLAY_SOLVER_EXEC=1|0`.
`scripts/eval/verify_replay.py data/test.json` replays every gold call (all served, identical text),
rewritten-but-equivalent calls (served) and wrong calls (missed).

## Answer judge

`JUDGE_BACKEND=claude` (default) calls `claude-sonnet-5-5` with the official prompt and the same
question / ground truth / prediction input. The score is read from the verdict's `"Score"` field (the official
parser takes the first number in the text, which fails when the judge writes a sentence first) and clipped
to [0, 1]. The scoring loop first collects all answers to judge, judges them concurrently
(`JUDGE_THREADS`, default 16) and then runs the official loop on the cached verdicts. Every verdict is logged
to `logs/scores/LLM_scores.jsonl`, so `scripts/eval/final_rescore.sh <tag>` and
`scripts/eval/paired_bootstrap.py` reuse them without new API calls. `JUDGE_BACKEND=openai` restores the
official gpt-4o-mini judge (`JUDGE_API_KEY`, `JUDGE_BASE_URL`, `JUDGE_MODEL`). A full evaluation costs about
$3 (974 judge calls).

## Running

```bash
bash scripts/eval/final_eval.sh <model path or HF id> <tag>        # vLLM up -> e2e -> step -> vLLM down
python scripts/eval/final_summary.py <tag>[=<label>] ...           # step, e2e and replay-outcome tables
python scripts/eval/paired_bootstrap.py <tag_a> <tag_b>            # paired 95% CI of Ans.(b) - Ans.(a)
```

Environment variables of `final_eval.sh`: `VLLM_PY` (python with vLLM), `EVAL_PY` (harness python),
`SERVE_ARGS` (default: the `rope_theta=5e6` override needed by OpenEarthAgent-4B; Qwen3.5 models use
`--limit-mm-per-prompt {"image":0,"video":0}`), `STEP=0` (end-to-end only), `PORT`, `BATCH` (32), `STEP_N`
(8 step-mode shards), `TEMP` (0.6), `OEA_IMAGE_LIST=1` (append `Images: img_1[, img_2]` to the question, as in
the GeoQuest training data). The lower-level scripts `eval_e2e_replay.sh`, `run_step_sharded.sh` and
`eval_step_api.sh` work with any OpenAI-compatible endpoint (`MODEL`, `BASE_URL`, `KEY_ENV`, `TAG`).

Outputs: `tool_server/tf_eval/results/final/<tag>_e2e.json`, `<tag>_step.json` (official metric dicts) and
`<tag>_replay_stats.txt`; per-sample predictions in `tool_server/tf_eval/results/infer/<tag>_*_ckpt.jsonl`.

Metrics: step-by-step Inst., Tool., ArgN., ArgV., Summ. (reference history given, next action scored);
end-to-end Per., Op., Logic., GIS. (tool-call F1 per tool category), AnyOr., SameO., Uni. (route fidelity),
Ans. (judged answers, 1,024 non-generation questions) and Gen. (145 generation tasks, official rule).
