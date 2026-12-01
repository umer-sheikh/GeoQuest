<div align="center">
<h1>GeoQuest: Coverage-Guided Continual Adaptation<br>of Geospatial Tool-Using Agents</h1>

**Abhishek Basu · Hosam Elgendy · Muhammad Umer Sheikh**

Mohamed bin Zayed University of Artificial Intelligence (MBZUAI)<br>
CV805 Life-long Learning, Group G10 — Final project

</div>

<p align="center">
  <img src="assets/geoquest/pipeline.png" width="900" alt="GeoQuest pipeline">
  <br><em>GeoQuest. (1) Offline mining seeds a coverage memory from the training set. (2) A scene is sampled
  and an LLM proposes a question and a tool route; a coverage gate checks motif, route and query-cluster
  counts and returns rejected proposals with a reason. (3) Accepted routes get programmatic arguments,
  donor observations and re-executed mathematics, are verified, probed with Exp-8 and mixed with real
  data for continued SFT.</em>
</p>

## Abstract

Tool-augmented geospatial agents combine perception, spatial analysis and numerical reasoning to answer
questions about Earth observation data. Improving such an agent after its initial training requires it to
learn unfamiliar tool compositions without losing established skills, yet unreliable tool execution and
evaluation make it hard to separate policy improvements from artefacts of the environment. We study this
problem with [OpenEarthAgent](https://github.com/mbzuai-oryx/OpenEarthAgent) and introduce **GeoQuest**, a
coverage-guided generator of synthetic geospatial tool-use trajectories. We first build a reproducible
replay-based evaluation protocol with executable mathematical fallbacks and a revised answer judge. Three
multi-turn reinforcement learning experiments show that gains in judged answers can come with excessive tool
calls, non-termination and forgetting. An analysis of a stronger supervised baseline reveals a compositional
shift: 36.2% of test questions require ordered tool sequences absent from training, with answer scores of
33.2 on unseen routes versus 86.1 on seen routes. GeoQuest targets this gap with typed tool contracts, a
hierarchical coverage memory, scene-conditioned question and route proposal, programmatic argument
construction, donor observations and structural verification. It expands observed route coverage from 85 to
311 with 3,500 generated trajectories. Against a prompt-matched baseline, its strongest configuration improves
operation-tool F1 by 22.0 points and perception-tool F1 by 3.9 points, but its answer score falls from 70.90
to 69.47 (paired-bootstrap 95% CI of the change: −3.36 to +0.50), while continued training on real data
alone reaches 71.17. These results separate gains in tool selection from gains in grounded task completion,
and show that compositional coverage, observation fidelity and skill retention must be addressed together.

## Contents

- [What this repository contains](#what-this-repository-contains)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Reproducing the report](#reproducing-the-report)
  - [1. Evaluation protocol (§3, §7.1)](#1-evaluation-protocol-3-71)
  - [2. Backbone study (Table 1)](#2-backbone-study-table-1)
  - [3. Multi-turn GRPO (§4, §7.2)](#3-multi-turn-grpo-4-72)
  - [4. Compositional OOD analysis (§4, Fig. 1)](#4-compositional-ood-analysis-4-fig-1)
  - [5. GeoQuest (§5, §7.3–7.4)](#5-geoquest-5-7374)
- [Results](#results)
- [Compute and cost](#compute-and-cost)
- [Limitations](#limitations)
- [Credits, team and citation](#credits-team-and-citation)

## What this repository contains

This code extends the official OpenEarthAgent code, tool registry and dataset (Shabbir et al., ECCV 2026),
which we do not claim as our own; the original README is kept in
[`docs/OPENEARTHAGENT_README.md`](docs/OPENEARTHAGENT_README.md) (live tool server, demo, original training).
The first commit of this repository is the unmodified upstream code (`mbzuai-oryx/OpenEarthAgent@9229c53`),
so `git diff HEAD~1` shows exactly what we changed. Our additions:

| Component | Files | Report |
|---|---|---|
| Replay environment: each tool call answered from the sample's reference trajectory; Calculator/Solver executed on a miss | `tool_server/tool_workers/cache_manager/{replay_cache_manager,calc_exec,solver_exec}.py`, `--tool_mode replay` in `tool_server/tf_eval/{evaluator,utils/arguments,tool_inferencer/base_inferencer}.py` | §3, App. B |
| Claude Sonnet 5.5 answer judge (official `EVAL_PROMPT`, `"Score"` parsing, cached + parallel verdicts, rescoring) | `tool_server/tf_eval/tasks/rsagent/task.py` | §3, App. A |
| vLLM-served evaluation on one GPU (concurrent e2e, sharded step mode, summary tables, paired bootstrap) | `scripts/eval/*`, `tool_server/tf_eval/models/openai.py` | §6, §7 |
| Qwen3.5-4B / 9B backbone SFT on one 32 GB GPU (also the continued-SFT trainer for GeoQuest) | `scripts/train/{train_qwen35_sft.py,run_qwen35_sft.sh}` | Table 1, App. D |
| Multi-turn GRPO trainer, replay RL environment, judge reward, prompt sets of Exp-1/2/3 | `rl/` | §4, §7.2, App. C |
| Compositional OOD (route / motif) analysis | `scripts/analysis/ood_analysis.py` | §4, Fig. 1, App. E |
| GeoQuest generator, difficulty probe, dataset builder, run presets | `geoquest/`, `scripts/geoquest/` | §5, §7.3–7.4, App. F–G |
| Final evaluation outputs of every model in the report | `tool_server/tf_eval/results/final/` | Tables 1, 3, 4, 16 |

## Repository layout

```
GeoQuest/
├── geoquest/                     # GeoQuest (§5); see docs/GEOQUEST.md for the component -> code map
│   ├── prep_contracts.py         #   offline: typed tool contracts + mined argument conventions
│   ├── prep_mine.py              #   offline: route/motif keys, question embeddings, donor-observation bank, scene stats
│   ├── prep_memory.py            #   offline: motif -> route -> query-cluster memory seeded with train
│   ├── contracts.py memory.py    #   contract checks; coverage memory + gate + rebalancing
│   ├── generate.py refexp.py     #   scene sampler, proposer, argument suggester, trace writer, math re-execution, verifier
│   ├── probe.py                  #   difficulty probe (Exp-8 on each generated question, replayed from the trace)
│   └── build.py                  #   dataset builder: real anchor + GeoQuest traces -> SFT file
├── rl/                           # multi-turn GRPO (§4): grpo_train.py, replay_env.py, reward.py, prompts/, run_grpo.sh
├── scripts/
│   ├── eval/                     # final_eval.sh (protocol), final_summary.py, paired_bootstrap.py, verify_replay.py, ...
│   ├── train/                    # train_qwen35_sft.py (+ upstream train.py for OpenEarthAgent-4B)
│   ├── geoquest/                 # run_prep.sh, generate.sh, run_probe.sh, run_sft.sh (one preset per report run)
│   └── analysis/ood_analysis.py
├── tool_server/                  # upstream harness (tf_eval) and tools; replay cache in tool_workers/cache_manager/
│   └── tf_eval/results/final/    # official metric dicts + replay statistics for every evaluated model
├── docs/                         # EVALUATION.md, GEOQUEST.md, geoquest_samples.md, upstream README and tool guides
└── requirements/                 # harness.txt, vllm.txt, qwen35.txt (+ upstream requirement files)
```

## Setup

Everything in the report runs on **one NVIDIA RTX 5000 Ada (32 GB)**. Replay evaluation needs no tool
server, tool GPU, QGIS or external tool API; only the policy uses the GPU.

### Environments

Three Python environments are used because the 4B and Qwen3.5 models need different vLLM versions:

| Name | Purpose | Install |
|---|---|---|
| `harness` | official `tf_eval` harness (CPU only) | `conda create -n harness python=3.10 && pip install -r requirements/harness.txt && pip install -e . --no-deps` |
| `vllm` | serving OpenEarthAgent-4B; GRPO training | `conda create -n vllm python=3.10 && pip install -r requirements/vllm.txt` |
| `qwen35` | Qwen3.5 SFT + serving; GeoQuest generation, probe and dataset building | `conda create -n qwen35 python=3.12 && pip install -r requirements/qwen35.txt` (see notes in the file) |

Scripts take the interpreters from `EVAL_PY` (harness), `VLLM_PY` (server) and `PY` (training / GeoQuest),
e.g. `EVAL_PY=$CONDA_PREFIX_harness/bin/python`. They default to `python`.

### Data and models

```bash
# OpenEarthAgent dataset (train.json: 14,538 traces, test.json: 1,169 questions). Replay evaluation and
# GeoQuest only need the two JSON files; images are needed only for live tools.
huggingface-cli download MBZUAI/OpenEarthAgent --repo-type dataset --local-dir data
# Models
huggingface-cli download MBZUAI/OpenEarthAgent --local-dir models/OpenEarthAgent   # released 4B agent
huggingface-cli download Qwen/Qwen3.5-9B           --local-dir models/Qwen3.5-9B
huggingface-cli download Qwen/Qwen3.5-4B           --local-dir models/Qwen3.5-4B
huggingface-cli download Qwen/Qwen3-Embedding-0.6B --local-dir models/Qwen3-Embedding-0.6B   # GeoQuest
```

API keys go in `.env` at the repository root (never committed):

```
ANTHROPIC_API_KEY=...      # Sonnet 5.5 judge, Haiku 5.5 reward judge and GeoQuest generator
```

Sanity check of the replay environment (no model, no tools; every gold call must be served):

```bash
$EVAL_PY scripts/eval/verify_replay.py data/test.json
# oracle calls=4751 served=4751 (100.00%) text_diff=0
```

## Reproducing the report

### 1. Evaluation protocol (§3, §7.1)

`final_eval.sh` starts vLLM, runs the official end-to-end and step-by-step modes in the replay environment
with the Sonnet judge, stops vLLM and writes `tool_server/tf_eval/results/final/<tag>_{e2e,step}.json` and
`<tag>_replay_stats.txt`. Details of the match rules and the judge: [`docs/EVALUATION.md`](docs/EVALUATION.md).

```bash
# released OpenEarthAgent-4B (vLLM 0.13; the rope_theta=5e6 override is the default SERVE_ARGS)
VLLM_PY=<vllm env>/bin/python EVAL_PY=<harness env>/bin/python \
  bash scripts/eval/final_eval.sh MBZUAI/OpenEarthAgent final_oea_4b
python scripts/eval/final_summary.py final_oea_4b="OpenEarthAgent-4B"     # tables as in the report
bash scripts/eval/final_rescore.sh final_oea_4b                           # rescoring from logged verdicts
python scripts/eval/paired_bootstrap.py <tag_a> <tag_b>                   # paired 95% CI of the Ans. change
```

Useful switches: `STEP=0` (end-to-end only), `JUDGE_BACKEND=openai` (official gpt-4o-mini judge),
`REPLAY_CALC_MODE=arith REPLAY_SOLVER_EXEC=0` (earlier protocol used for GRPO), `RSAGENT_NUM_SAMPLE=40`
(quick run). Without the RoPE-θ override the 4B model loops on its planning turn: its checkpoint stores
`rope_theta` in the transformers-5 `rope_parameters` field, which vLLM with transformers < 5 ignores.

### 2. Backbone study (Table 1)

```bash
PY=<qwen35 env>/bin/python bash scripts/train/run_qwen35_sft.sh 9b   # Exp-8: Qwen3.5-9B + LoRA r64, lr 1e-4, 1 epoch (8.8 h)
PY=<qwen35 env>/bin/python bash scripts/train/run_qwen35_sft.sh 4b   # Exp-9: Qwen3.5-4B full fine-tune, lr 2e-5 (4.2 h)
VLLM_PY=<qwen35 env>/bin/python SERVE_ARGS='--limit-mm-per-prompt {"image":0,"video":0}' \
  bash scripts/eval/final_eval.sh models/OpenEarthAgent-qwen35-9b final_qwen35_9b
```

Both use the official data, system prompt, loss masking (assistant turns only) and the no-thinking chat
template of OpenEarthAgent, which is saved into the output model. Untrained Qwen3.5 baselines are evaluated
with thinking off.

### 3. Multi-turn GRPO (§4, §7.2)

```bash
PY=<vllm env>/bin/python bash rl/run_grpo.sh exp1   # 300 stratified prompts, answer-only reward, Sonnet judge
PY=<vllm env>/bin/python bash rl/run_grpo.sh exp2   # 273 frontier prompts (SFT pass rate in [1/8, 7/8]), Haiku judge
PY=<vllm env>/bin/python bash rl/run_grpo.sh exp3   # paraphrased prompts + generation quota + cache-hit reward + KL 0.02
python rl/merge_adapter.py checkpoints/rl/exp1/final models/OpenEarthAgent-grpo-exp1
REPLAY_CALC_MODE=arith REPLAY_SOLVER_EXEC=0 bash scripts/eval/final_eval.sh models/OpenEarthAgent-grpo-exp1 grpo_exp1
```

One process holds the policy (LoRA r 64, α 128 on all linear layers) and a vLLM child process (sleep mode
during the update, LoRA reloaded every step) that plays G = 8 rollouts for each of 8 prompts in
`rl/replay_env.py`, the end-to-end harness in replay mode one turn at a time (replaying the 1,169 recorded
baseline responses reproduces every conversation). Group-normalised advantages, equal-reward groups skipped,
token-level policy gradient on assistant tokens, one AdamW step per batch (lr 2e-5, 5 warm-up steps), 2 epochs.
The prompt sets are in `rl/prompts/`; Exp-2 and Exp-3 prompts come only from training data.

### 4. Compositional OOD analysis (§4, Fig. 1)

```bash
python scripts/analysis/ood_analysis.py                     # train vs test routes and motifs
python scripts/analysis/ood_analysis.py --ckpt tool_server/tf_eval/results/infer/final_qwen35_9b_replay_ckpt.jsonl
```

Output: 85 train routes vs 204 test routes; 423 test questions (36.2%) use a route never seen in training,
none uses an unseen tool; of these, 243 share a training motif, 55 are family sub-routes and 101 are one
family edit away (94% within one edit). With `--ckpt`, exact-route match and Ans. for seen vs unseen routes.

<p align="center"><img src="assets/geoquest/compositional_shift.png" width="820" alt="Compositional shift"></p>

### 5. GeoQuest (§5, §7.3–7.4)

Component-by-component description and the mapping from the report to the code:
[`docs/GEOQUEST.md`](docs/GEOQUEST.md). Readable generated traces: [`docs/geoquest_samples.md`](docs/geoquest_samples.md).

```bash
export PY=<qwen35 env>/bin/python EVAL_PY=<harness env>/bin/python
bash scripts/geoquest/run_prep.sh                 # stage 1: contracts, miner, donor bank, memory seed -> data/geoquest/prep
bash scripts/geoquest/generate.sh run1            # stages 2-3: 3,500 traces, ~20 min with 32 workers, ~$4.7 (Haiku 5.5)
bash scripts/geoquest/generate.sh tc1             # focused runs used by the later variants: cd1, tc1, tf1, tf2
bash scripts/geoquest/run_probe.sh models/OpenEarthAgent-qwen35-9b exp8_qwen35_9b data/geoquest/run1   # difficulty probe
STEP=0 bash scripts/geoquest/run_sft.sh final_2   # build data + continued SFT from Exp-8 + final-protocol eval (run 6)
STEP=0 bash scripts/geoquest/run_sft.sh real_only # real-data-only continuation (run 8)
bash scripts/geoquest/run_sft.sh control          # Exp-8 evaluated with the image-list prompt (control, 70.90)
python scripts/eval/paired_bootstrap.py final_exp8_imglist final_geoquest_final_2
```

`run_sft.sh` has one preset per run of Tables 3, 4 and 15 (`gq1`, `gq2`, `gq3`, `gq_cd`, `final`,
`final_2`, `final_3`, `real_only`, `control`). From the stored generation runs, `geoquest.build` reproduces
the training file of every run byte for byte. LLM generation itself is not deterministic, so regenerated
traces will differ from ours.

## Results

All numbers come from the files in `tool_server/tf_eval/results/final/` (official metric code, replay
protocol, Sonnet 5.5 judge). Ans. is the judged answer score on the 1,024 non-generation questions.

**Evaluation reliability (§7.1).** Step-by-step metrics reproduce the paper within 0.3 points
(Inst./Tool./ArgN./ArgV. 99.49/97.23/96.15/62.38 vs. 99.51/97.18/96.08/62.10). Replacing only the judge
on identical predictions moves Ans. from 52.60 to 65.78, almost entirely on GIS (67.93 → 90.17), because
gpt-4o-mini scores answers such as "None; both are within 100 m" as wrong for a reference stating that all
are within 100 m. Executing Solver on a cache miss raises a same-script control from 64.45 to 66.16 and
reproduces all 187 gold Solver calls.

**Supervised baselines (Table 1).**

| Model | Per. | Op. | Logic. | GIS. | Uni. | Ans. | Gen. | Cache miss |
|---|---|---|---|---|---|---|---|---|
| OpenEarthAgent-4B (released) | 52.53 | 54.18 | 55.27 | 97.58 | 70.57 | 66.82 | 72.41 | 18.8% |
| Qwen3.5-4B, no SFT | 24.04 | 9.60 | 17.06 | 58.88 | 23.61 | 18.76 | 32.41 | 68.7% |
| Qwen3.5-4B + full SFT | 44.38 | 41.40 | 44.01 | 95.90 | 67.15 | 66.20 | 63.45 | 24.2% |
| Qwen3.5-9B, no SFT | 31.76 | 26.04 | 26.62 | 70.23 | 43.37 | 29.56 | 36.55 | 60.2% |
| **Qwen3.5-9B + LoRA SFT (Exp-8)** | 48.32 | 43.48 | 56.49 | 98.68 | 74.51 | **69.93** | 66.21 | 29.8% |

**Multi-turn GRPO (Table 2;** earlier protocol, mean of two evaluation runs, not comparable with Table 1).

| Run | Ans. | GIS Ans. | Per. Ans. | Per. F1 | Op. F1 | Gen. | No answer | Miss rate |
|---|---|---|---|---|---|---|---|---|
| SFT baseline | 65.64 | 90.84 | 30.69 | 52.73 | 52.08 | 72.07 | 45 | 25–26% |
| Exp-1: stratified | 68.03 | 91.24 | 35.83 | 35.62 | 26.61 | 63.79 | 161 | 43% |
| Exp-2: frontier prompts | 67.09 | 90.05 | 35.24 | 48.59 | 48.17 | 60.69 | 10.5 | 31–32% |
| Exp-3: shaped + KL | 65.92 | 92.15 | 29.54 | 30.55 | 31.88 | 59.66 | 193 | 47% |

Every run trades one skill for another: Exp-1 learns to search the cache (OCR calls 13 → 134), Exp-2 gives
the cleanest gain but Gen. falls by 11.4, and Exp-3's hit-ratio reward teaches phrase search
(TextToBbox calls 639 → 2,625).

**GeoQuest (Table 3).** All models start from Exp-8 and are evaluated with the image-list prompt.

| Model | Per. F1 | Op. F1 | Logic. F1 | GIS F1 | Uni. | Ans. | Gen. |
|---|---|---|---|---|---|---|---|
| Control: Exp-8, no further training | 51.48 | 44.92 | 57.27 | 98.40 | 77.07 | 70.90 | 66.21 |
| GeoQuest FINAL (run 5) | **65.45** | 55.21 | **60.79** | **98.98** | **78.27** | 66.97 | **72.41** |
| GeoQuest FINAL_2 (run 6) | 55.36 | 66.93 | 59.29 | 97.60 | 76.73 | 69.47 | 69.66 |
| GeoQuest FINAL_3 (run 7) | 49.62 | **69.17** | 56.66 | 97.48 | 74.17 | 68.52 | – |
| Real-data-only continued SFT (run 8) | – | – | – | – | – | **71.17** | – |
| Δ run 6 vs. control | +3.88 | +22.01 | +2.02 | −0.80 | −0.34 | −1.43 | +3.45 |

Paired-bootstrap changes in Ans. (95% CI): FINAL_2 − control −1.44 [−3.36, +0.50]; FINAL_3 − control
−2.39 [−4.33, −0.42]; real-only − control +0.27 [−1.48, +2.09]; FINAL_3 − real-only −2.66 [−4.75, −0.75].
The first generation run expands observed motifs from 30 to 158 and routes from 85 to 311. Broader route
coverage substantially improves tool-call metrics but not answer accuracy, and two-image questions regress
whenever synthetic traces are added. The real-data-only continuation remains the strongest model.
`final_summary.py` prints every metric of every run, including the full metrics of run 8, which are
logged in its result files but not shown in the report.

<p align="center"><img src="assets/geoquest/results.png" width="820" alt="Coverage, answer change and retention"></p>

**Synthetic-data variants (Table 4).** Runs 1–3 are compared with Exp-8 (69.93), runs 5–8 with the
image-list control (70.90).

| Run (`run_sft.sh`) | Main change | Ans. | Principal finding |
|---|---|---|---|
| 1 `gq1` | diverse anchor + 3,500 traces, 2 epochs | 66.54 | identical retries loop under replay |
| 2 `gq2` | mostly hard traces (300 easy + 2,648 hard) | 66.33 | best step Tool. (98.23); no end-to-end gain |
| 3 `gq3` | exact Exp-8 recipe, raw observations | 64.90 | loops come from the data, not the format |
| 4 `gq_cd` | 900 single-image damage traces + image list | 64.31 | ChangeDetection misuse 130 → 33 of 468; stops early |
| 5 `final` | ≥ 3 tools, test-style argument conventions | 66.97 | best Per. F1; attribute templates collapse |
| 6 `final_2` | flow-matched anchor, phrase/attribute rules | 69.47 | best synthetic Ans.; Op. F1 66.93 |
| 7 `final_3` | per-flow hints, 2,000 fresh traces | 68.52 | two-image questions fall to 42.6 |
| 8 `real_only` | flow-matched anchor, no synthetic traces | 71.17 | the recipe itself does not reduce Ans. |

## Compute and cost

| Step | Time / cost |
|---|---|
| Final evaluation of OpenEarthAgent-4B (end-to-end + step) | 43 min + ~3 min and ~$3 of Sonnet judging |
| Exp-8 SFT (Qwen3.5-9B LoRA) | 8.8 h |
| GRPO Exp-1 / 2 / 3 | 101 / 136 / 161 min; $18.6 / $3.5 / $1.7 of judge calls |
| GeoQuest generation | $4.67 per 3,500 traces (run1); $2.67 per 1,000 (tc1) |
| GeoQuest continued SFT + evaluation | 2.3–3 h + 1.3 h per run |

Generated GeoQuest traces, SFT files and trained models are not stored in git because of their size.

## Limitations

(i) Sample-specific replay provides reference outputs and rejects off-reference paths, so gains in cache
compatibility are not real tool competence. (ii) Donor observations need not match the sampled scene, and the
verifiers do not guarantee semantic consistency (Fig. 4 of the report). (iii) Generation and anchor
selection use aggregate benchmark statistics (route proportions, question categories, argument conventions)
and test-question embeddings for near-duplicate rejection. No test question, answer, trajectory or image is
used as a training example, but the test split informed design choices and repeated comparisons; results
are benchmark-informed exploratory adaptation. (iv) The backbone study changes size and recipe together,
and many GeoQuest variants change several components at once. (v) We evaluate alternative single-stage
adaptations rather than a stream of sequential tasks.

## Credits, team and citation

The OpenEarthAgent framework, tool registry, dataset, harness and released model are by Shabbir et al.
(ECCV 2026); please cite their work when using this code.

**Team contributions.** *Abhishek Basu:* related work, baseline reproduction, evaluation protocol and
answer-judge analysis, backbone comparison, benchmark and failure analysis. *Hosam Elgendy:* live-tool
audit, replay environment, reward/judge validation, rollout difficulty probing, GRPO failure analysis and the
compositional OOD investigation. *Muhammad Umer Sheikh:* multi-turn GRPO trainer and RL experiments, the
GeoQuest generator and data construction, continued-SFT experiments, synthetic-data ablations and final
analysis.

```bibtex
@misc{basu2026geoquest,
  title  = {GeoQuest: Coverage-Guided Continual Adaptation of Geospatial Tool-Using Agents},
  author = {Basu, Abhishek and Elgendy, Hosam and Sheikh, Muhammad Umer},
  note   = {CV805 Life-long Learning final project report, MBZUAI},
  year   = {2026}
}

@inproceedings{shabbir2026openearthagent,
  title     = {OpenEarthAgent: A Unified Framework for Tool-Augmented Geospatial Agents},
  author    = {Shabbir, Akashah and Sheikh, Muhammad Umer and Munir, Muhammad Akhtar and Debary, Hiyam and
               Fiaz, Mustansar and Zaheer, Muhammad Zaigham and Fraccaro, Paolo and Khan, Fahad Shahbaz and
               Khan, Muhammad Haris and Zhu, Xiao Xiang and Khan, Salman},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026}
}
```
