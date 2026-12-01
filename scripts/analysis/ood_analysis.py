"""Compositional OOD analysis - is the test set out of distribution w.r.t. the training set?

A *flow* is the ordered list of tool names in a gold trajectory (Terminate included). Both
splits are grouped by flow and test flows are compared with train flows:
  1. split statistics, and how many test samples use a flow that never occurs in train (OOD)
  2. the largest OOD test flows
  3. relation of OOD flows to train at the level of tool families (DET, MATH, DESC, ...):
     same family signature / family sub-route / one family edit / further
  4. (--ckpt) a model's e2e predictions: predicted flow == gold flow and Ans., in- vs out-of-distribution.
     Scores are the judge verdicts logged in logs/scores/LLM_scores.jsonl by that eval run.

  python scripts/analysis/ood_analysis.py [--ckpt tool_server/tf_eval/results/infer/<tag>_e2e_ckpt.jsonl]
"""
import argparse, collections, json, os, re, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from rl.replay_env import is_generative  # noqa: E402

NAME_RE = re.compile(r'"name"\s*:\s*"([A-Za-z_]+)"')
FAMILY = {  # tools that play the same role in a route
    "TextToBbox": "DET", "ObjectDetection": "DET", "SegmentObjectPixels": "DET",
    "Calculator": "MATH", "Solver": "MATH",
    "RegionAttributeDescription": "DESC", "ImageDescription": "DESC", "OCR": "DESC",
    "DrawBox": "VIS", "AddText": "VIS", "Plot": "VIS", "DisplayOnMap": "VIS", "DisplayOnGeotiff": "VIS",
    "ShowIndexLayer": "VIS", "CountGivenObject": "CNT", "ChangeDetection": "CHG", "GoogleSearch": "SEARCH",
}


def flow(turns):
    """Tool names of the assistant turns, in order (regex fallback for malformed JSON turns)."""
    seq = []
    for text in turns:
        try:
            names = [a["name"] for a in json.loads(text).get("actions", [])]
        except Exception:
            names = NAME_RE.findall(text)
        if names:
            seq.append("+".join(names))  # '+' would mark parallel calls (none occur)
    return tuple(seq)


def gold_flow(sample):
    return flow(t["value"] for t in sample["conversation"] if t["from"] == "gpt")


def family_signature(f):
    """Flow -> family names with repeats collapsed, e.g. (DET, MATH, Terminate)."""
    out = []
    for t in f:
        c = FAMILY.get(t, t)
        if not out or out[-1] != c:
            out.append(c)
    return tuple(out)


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def is_subsequence(a, b):
    it = iter(b)
    return all(x in it for x in a)


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.json")
    ap.add_argument("--test", default="data/test.json")
    ap.add_argument("--ckpt", help="e2e checkpoint of a model (optional, part 4)")
    ap.add_argument("--scores", default="logs/scores/LLM_scores.jsonl")
    a = ap.parse_args()
    train, test = json.load(open(a.train)), json.load(open(a.test))
    tr = collections.Counter(gold_flow(x) for x in train)
    te = collections.Counter(gold_flow(x) for x in test)

    # 1. split statistics and in- vs out-of-distribution test flows
    print("== 1. train vs test")
    for name, data, c in (("train", train, tr), ("test", test, te)):
        flows = [gold_flow(x) for x in data]
        tools = {t for f in c for t in f}
        print(f"{name}: {len(data)} samples, {len(c)} unique flows ({sum(v == 1 for v in c.values())} singletons), "
              f"{len(tools)} tools, {sum(map(len, flows)) / len(flows):.1f} steps/trace, "
              f"Calculator in {pct(sum('Calculator' in f for f in flows), len(flows))}, "
              f"GetAreaBoundary in {pct(sum('GetAreaBoundary' in f for f in flows), len(flows))}")
    ood = {f: n for f, n in te.items() if f not in tr}
    n_ood = sum(ood.values())
    print(f"test flows also in train: {len(te) - len(ood)} groups, {len(test) - n_ood} samples ({pct(len(test) - n_ood, len(test))})")
    print(f"test flows never in train (OOD): {len(ood)} groups, {n_ood} samples ({pct(n_ood, len(test))})")
    print(f"  same tool set as a train flow: {sum(n for f, n in ood.items() if any(set(f) == set(g) for g in tr))}")
    print(f"  with a tool never used in train: {sum(n for f, n in ood.items() if set(f) - {t for g in tr for t in g})}")
    print(f"train flows never in test: {sum(f not in te for f in tr)} ({sum(n for f, n in tr.items() if f not in te)} train samples)")

    # 2. largest OOD flows
    print("\n== 2. largest test flows never seen in train")
    for f, n in sorted(ood.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  {n:3d}  {' -> '.join(f)}")

    # 3. OOD flows vs train at the family level
    sigs = {family_signature(f) for f in tr}
    rel = collections.Counter()
    ORDER = ["same family signature (other tool / repeat count)", "family sub-route (steps dropped)",
             "one family edit (insert or replace one step)", "further"]
    for f, n in ood.items():
        s = family_signature(f)
        if s in sigs:
            rel["same family signature (other tool / repeat count)"] += n
        elif any(is_subsequence(s, t) for t in sigs):
            rel["family sub-route (steps dropped)"] += n
        elif min(edit_distance(s, t) for t in sigs) == 1:
            rel["one family edit (insert or replace one step)"] += n
        else:
            rel["further"] += n
    print(f"\n== 3. OOD test flows vs the {len(sigs)} train family signatures")
    for k, n in sorted(rel.items(), key=lambda kv: ORDER.index(kv[0])):
        print(f"  {n:3d} ({pct(n, n_ood)})  {k}")

    # 4. a model's predictions: does it follow the gold flow, and does it answer right, ID vs OOD?
    if a.ckpt:
        verdict = {}
        if os.path.exists(a.scores):
            for line in open(a.scores):
                r = json.loads(line)
                m = re.search(r'"Score"\s*:\s*([-+]?\d*\.?\d+)', r["evaluation"])  # same parsing as the Claude judge
                verdict[(r["question"], r["predicted"])] = min(1.0, max(0.0, float(m.group(1)))) if m else 0.0
        rows = collections.defaultdict(list)
        for line in open(a.ckpt):
            r = json.loads(line)["results"]["results"]
            x = test[int(r["meta_data"]["sample_num"])]
            g = gold_flow(x)
            p = flow(m["content"] for m in r["conversation"] if m["role"] == "assistant")
            score = None if is_generative(x) else verdict.get((r["meta_data"]["text"], r.get("final_answer")), 0.0)
            rows["in train" if g in tr else "not in train"].append((p == g, score))
        print(f"\n== 4. predictions of {a.ckpt}")
        for k, v in rows.items():
            s = [sc for _, sc in v if sc is not None]  # Ans. over non-generation samples, as the official metric
            ans = f"{100 * sum(s) / len(s):.1f}" if s else "-"
            print(f"  gold flow {k}: n {len(v)}, predicted flow = gold {pct(sum(m for m, _ in v), len(v))}, Ans. {ans}")


if __name__ == "__main__":
    main()
