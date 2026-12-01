# GeoQuest: implementation guide (§5 and App. F–G of the report)

GeoQuest synthesises OpenEarthAgent-format trajectories that combine familiar tools in under-represented
ways. It couples every question with an explicit tool route before the trace is written, constrains both
with typed tool contracts, and steers generation towards under-covered compositions through a hierarchical
coverage memory. It produces structurally checked synthetic experience, not live-executed ground-truth
demonstrations. About 2.5k lines of Python; LLM calls use Claude Haiku 5.5 with prompt caching.

```
C, keys, obs_bank, scene_stats <- offline_mining(D0)                      # run_prep.sh
M <- seed_coverage_memory(keys, typed_virtual_motifs(C))
while |S| < N:                                                            # generate.sh
    scene <- sample_scene(scene_stats); summary <- coverage_summary(M)
    q, route, notes <- LLM_propose(scene, summary, C)
    if not type_check(route, scene, C): return_reason(); continue
    if gate(q, route, M) rejects: return_reason_and_alternatives(); continue
    args <- suggest_arguments(q, route, notes, C)
    trace <- write_trace(q, route, args, donors(obs_bank))
    trace <- maybe_add_recovery(reexecute_math(trace))
    if verify(trace) fails and verify(repair(trace)) fails: drop; continue
    S.store(trace); M.update(trace); every 200 accepts: rebalance(M)
for trace in S: trace.difficulty <- easy if route(Exp-8, trace) == trace.route else hard   # run_probe.sh
return SFT(Exp-8, real_anchor(D0) + select(S))                            # run_sft.sh
```

## Report component → code

| Report (§5) | Code | Notes |
|---|---|---|
| Typed tool contracts C_j | `geoquest/prep_contracts.py` → `data/geoquest/prep/contracts.json`; checks in `geoquest/contracts.py` (`check_flow`, `check_args`) | types and preconditions from the tool documentation and worker code; required arguments, closed value sets, numeric ranges, up to 10 frequent-and-diverse representatives per argument (embedding cosine ≥ 0.8 or pattern) and phrase forms mined from all training calls |
| Trace miner + observation bank | `geoquest/prep_mine.py` | route, motif, question embedding (Qwen3-Embedding-0.6B, `geoquest/embed.py`), question type and source per trajectory; recorded observations, formats and error strings; scene statistics; test-question embeddings for near-duplicate rejection only |
| Tool families and motifs | `geoquest/common.py` (`family`, `motif_of`) | DET, MATH, DESC, VIS, CNT, CHG, SEARCH and GIS families; adjacent repeats collapsed |
| Hierarchical coverage memory + gate (Eq. 6) | `geoquest/memory.py`, seeded by `geoquest/prep_memory.py` | tree motif → route → query cluster; 30 motifs, 85 routes, 3,006 clusters and 465 virtual groups (one type-checked family edit) at the start. Accept if the route is valid, within one family edit of a training motif, n_motif < 300, n_route_synth < 60 and n_cluster < 3 (cosine ≥ 0.85); checks in order, first failure returned with the nearest under-covered alternatives; quotas rebalanced every 200 accepts (`DEFAULT_CFG`) |
| Scene sampler | `generate.py: sample_scene` | source, objects, GSD, image count or GIS context drawn from training statistics |
| Query and route proposer | `generate.py: p_system, p_user` | coverage summary (saturated groups to avoid, recent accepts, five under-covered groups ∝ 1/(n+1)), random persona (15) and question style (7); question first, then route |
| Argument construction | `generate.py: suggest_args`, `geoquest/refexp.py` | dataflow references, extraction rules (GSD, buffer, place, years), contract representatives, referring-expression rules for `top1` and qualified phrases; a small LLM call only picks among the top three representatives when rules cannot decide |
| Trace writer with donor observations | `generate.py: donors, w_system, w_user` | two recorded observations of the same tool per step, matched by key argument; names, counts and coordinates adapted, format kept |
| Mathematical re-execution | `generate.py: exec_math` | Calculator and Solver outputs recomputed with the official code (`calc_exec.py`, `solver_exec.py`), changed numbers propagated |
| Recovery traces | `generate.py: add_recovery, add_recovery_ttb` | ~10–12% of traces include a failed call followed by a corrected retry (`--recovery_share`); TextToBbox-only with the harness miss message for `testflow` |
| Structural verifier | `generate.py: verify` | schema and route preservation, argument keys/types/values against C_j, references and dataflow, provenance, successful re-execution, near-duplicates of training (MinHash) and test questions (cosine ≥ 0.85); one repair attempt, otherwise dropped and removed from memory |
| Trace store | `data/geoquest/<run>/traces.jsonl`, `rejected.jsonl`, `gate_log.jsonl`, `memory.json`, `report.json` | append-only; rejected traces keep their reasons, so training sets can be rebuilt without regenerating |
| Difficulty probe | `geoquest/probe.py`, `scripts/geoquest/run_probe.sh` | Exp-8 answers every stored question in the harness with the generated trace as the replay reference; easy if it predicts the generated route exactly |
| Dataset builder | `geoquest/build.py` | real anchor (diverse via memory clusters, or flow-matched) + selected GeoQuest traces → `data/geoquest/sft/<name>.json` |
| Continued SFT + evaluation | `scripts/geoquest/run_sft.sh` → `scripts/train/train_qwen35_sft.py`, `scripts/eval/final_eval.sh` | continues from Exp-8 with LoRA r 64 / α 128, lr 1e-4, Eq. 7 loss (assistant tokens only) |

## Generation runs (`scripts/geoquest/generate.sh`)

| Run | Focus (`GQ_FOCUS`) | Accepted | What changes |
|---|---|---|---|
| `run1` | none | 3,500 (3,836 proposals, $4.67) | coverage-guided generation over all scene kinds; afterwards 158 motif groups, 311 routes, 7,080 query clusters |
| `cd1` | `cd_single` | 900 | single-image damage/flood questions answered without ChangeDetection |
| `tc1` | `testconv` | 1,000 ($2.67) | argument conventions frequent in test but rare in training: qualified detection phrases (683), region-conditioned counting (336), flood/damage/colour classes, five single-image domains with realistic GSD priors |
| `tf1` | `testflow` | 1,416 (stopped) | routes sampled from the benchmark's route mix, attributes worded from the question, canonical TextToBbox phrases, 10% TextToBbox retry recovery |
| `tf2` | `testflow` | 2,000 | as `tf1` with per-route usage hints, canonical attribute names, no bounding-box-area questions |

Run-1 statistics: rejected by the gate as query too close / motif saturated / route full: 62 / 102 / 1;
rejected by the argument suggester / route check / verifiers: 419 / 26 / 483. Difficulty probe (easy / hard):
GIS 558 / 1,138; one image 163 / 1,150; GeoTIFF 103 / 171; two images 28 / 189.

## Dataset builds (`scripts/geoquest/run_sft.sh <preset>`)

| Preset | Run | `geoquest.build` data | Size |
|---|---|---|---|
| `gq1` | 1 | 3.5k diverse train + 3.5k run1, harness-format observations; 2 epochs | 7,000 |
| `gq2` | 2 | 3.5k train + 300 easy + 2,648 hard run1 traces (needs the probe) | 6,448 |
| `gq3` | 3 | 3.5k train + 3.5k run1, train.json observation format (Exp-8 recipe) | 7,000 |
| `gq_cd` | 4 | 2.5k train + all 2-image train + cd1 + 2-image run1 traces, image list | 3,880 |
| `final` | 5 | 3.5k train + all 2-image train + cd1 + tc1, ≥ 3 tools, ≤ 1 image | 5,044 |
| `final_2` | 6 | flow-matched anchor (2,500 single-image by route share, ~1,000 GIS, 2-image samples twice) + 1,413 tf1 + 790 tc1 | 6,287 |
| `final_3` | 7 | same anchor + 1,997 tf2 + 776 tc1 | 6,857 |
| `real_only` | 8 | the same 4,084-sample flow-matched anchor only | 4,084 |

From the stored generation runs, each preset rebuilds its training file byte for byte (seed 42).

## Use of benchmark information

Generation and anchor selection use aggregate benchmark statistics (route proportions, question categories,
argument conventions; `prep_contracts.py` reads only per-tool argument keys and values from test, and
`prep_mine.py` reads test questions only for the query-kind catalogue and the near-duplicate index).
Test-question embeddings are used to reject near-duplicates. No test question, answer, trajectory or image is
used as a training example, but the test split informed design choices and repeated comparisons, so the
results are benchmark-informed exploratory adaptation; a leave-motif-out development split would be needed for
a confirmatory study.

## Known failure mode

Structural verification does not ensure that observations match the scene or that the answer uses them.
In `gq_001135` (`dior_01040.jpg`, route TextToBbox → GoogleSearch → Calculator) the search observation comes
from an unrelated donor and the written answer (~230 m²) ignores the recomputed area (111.61 m²), yet the trace
passes every verifier. A consistency verifier requiring every number in the answer to appear in or follow from
the observations would reject it.
