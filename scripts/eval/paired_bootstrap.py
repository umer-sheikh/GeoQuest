"""Paired bootstrap of the end-to-end answer score (Ans.) between two evaluated models.

Per-sample judge scores are rebuilt from the e2e inference checkpoints and the cached judge verdicts
(logs/scores/LLM_scores.jsonl), so no new judge calls are made. Generation tasks are excluded, as in Ans.

    python scripts/eval/paired_bootstrap.py <tag_a> <tag_b> [--n 10000] [--seed 0]

prints mean Ans. of both models, the difference (b - a) and its 95% percentile interval.
"""
import argparse
import json
import os
import random
import re

GEN_TOOLS = {"DrawBox", "AddText", "Plot", "DisplayOnMap", "ShowIndexLayer", "DisplayOnGeotiff"}
INFER = "tool_server/tf_eval/results/infer/{}_replay_ckpt.jsonl"


def claude_score(text):
    """Same parsing as the Claude judge in task.py: the "Score" field, else the first number."""
    m = re.search(r'"Score"\s*:\s*([-+]?\d*\.?\d+)', text) or re.search(r"([-+]?\d*\.?\d+)", text)
    return min(1.0, max(0.0, float(m.group(1)))) if m else 0.0


def gold_tools(conv):
    names = []
    for t in conv:
        if t["from"] != "gpt":
            continue
        try:
            names += [a["name"] for a in json.loads(t["value"]).get("actions", [])]
        except Exception:
            pass
    return names


def per_sample(tag, verdicts):
    scores = {}
    for line in open(INFER.format(tag), encoding="utf-8"):
        r = json.loads(line)["results"]
        res, meta = r["results"], r["results"]["meta_data"]
        names = gold_tools(meta["conversation"])
        if len(names) >= 2 and names[-2] in GEN_TOOLS:
            continue  # generation task: scored by Gen., not Ans.
        q = meta["conversation"][0]["value"].split("\n\nQuestion:", 1)[1].strip()
        pred = res.get("final_answer")
        scores[r["idx"]] = claude_score(verdicts.get((q, meta["label"], pred), ""))
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag_a")
    ap.add_argument("tag_b")
    ap.add_argument("--scores", default="logs/scores/LLM_scores.jsonl")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    verdicts = {}
    for line in open(args.scores, encoding="utf-8"):
        try:
            v = json.loads(line)
            verdicts[(v["question"], v["ground_truth"], v["predicted"])] = v["evaluation"]
        except Exception:
            pass
    a, b = per_sample(args.tag_a, verdicts), per_sample(args.tag_b, verdicts)
    ids = sorted(set(a) & set(b))
    d = [b[i] - a[i] for i in ids]
    rng = random.Random(args.seed)
    boots = sorted(100 * sum(rng.choice(d) for _ in d) / len(d) for _ in range(args.n))
    print(f"n={len(ids)}  Ans {args.tag_a}={100 * sum(a[i] for i in ids) / len(ids):.2f}  "
          f"{args.tag_b}={100 * sum(b[i] for i in ids) / len(ids):.2f}")
    print(f"diff (b - a) = {100 * sum(d) / len(d):+.2f}  95% CI [{boots[int(0.025 * args.n)]:+.2f}, "
          f"{boots[int(0.975 * args.n) - 1]:+.2f}]")


if __name__ == "__main__":
    main()
