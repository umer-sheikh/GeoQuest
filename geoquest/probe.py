"""L. Difficulty Probe (per reference model).

  python -m geoquest.probe export --run data/geoquest/run1           # GeoQuest traces -> replay file
  bash scripts/geoquest/run_probe.sh <model> <tag> <run_dir> [n]        # harness e2e replay, n runs
  python -m geoquest.probe score --run data/geoquest/run1 --tag exp8_qwen35_9b

The reference model answers each GeoQuest query in the official harness; tools are replayed from the
GeoQuest trace itself. A run "matches" when its tool flow and arguments equal the GeoQuest trace.
pass_rate = matching runs / runs; label = easy if pass_rate >= tau_easy else hard. Raw runs are kept.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geoquest.common import NAME_RE, read_jsonl  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def strip_recovery(rec):
    conv = rec["sample"]["conversation"]
    if not rec.get("recovery"):
        return conv
    k = rec["recovery"]["step"]          # 1-based tool step of the failed call
    gpt_pos = [i for i, t in enumerate(conv) if t["from"] == "gpt"][1:]   # skip plan turn
    i = gpt_pos[k - 1]
    return conv[:i] + conv[i + 2:]


def export(run):
    recs = read_jsonl(os.path.join(run, "traces.jsonl"))
    out = [{"idx": r["idx"], "images": r["sample"]["images"], "conversation": strip_recovery(r)} for r in recs]
    path = os.path.join(run, "probe_replay.json")
    json.dump(out, open(path, "w"), ensure_ascii=False)
    print(path, len(out))


def norm_args(a):
    return json.dumps({k: (v.lower().strip() if isinstance(v, str) else v) for k, v in (a or {}).items()}, sort_keys=True)


def gold_steps(conv):
    out = []
    for t in conv:
        if t["from"] == "gpt":
            try:
                for x in json.loads(t["value"]).get("actions", []):
                    out.append((x["name"], x.get("arguments", {})))
            except Exception:
                pass
    return out


def pred_steps(conv):
    out = []
    for m in conv:
        if m["role"] != "assistant":
            continue
        try:
            for x in json.loads(m["content"]).get("actions", []):
                out.append((x.get("name"), x.get("arguments", {})))
        except Exception:
            out += [(n, {}) for n in NAME_RE.findall(m["content"])]
    return out


def score(run, tag, tau):
    recs = read_jsonl(os.path.join(run, "traces.jsonl"))
    gold = {r["idx"]: gold_steps(strip_recovery(r)) for r in recs}
    runs = {}
    files = sorted(glob.glob(os.path.join(ROOT, "tool_server/tf_eval/results/infer", f"probe_{tag}_r*_replay_ckpt.jsonl")))
    for f in files:
        for line in open(f):
            r = json.loads(line)["results"]["results"]
            idx = r["meta_data"]["sample_num"]
            p = pred_steps(r["conversation"])
            g = gold.get(idx)
            if g is None:
                continue
            pf, gf = [x for x, _ in p], [x for x, _ in g]
            first = next((i for i, (a, b) in enumerate(zip(pf, gf)) if a != b), min(len(pf), len(gf)) if pf != gf else None)
            args_ok = pf == gf and all(norm_args(pa) == norm_args(ga) for (_, pa), (n, ga) in zip(p, g) if n not in ("Terminate", "Calculator", "Solver", "Plot"))
            runs.setdefault(idx, []).append({"pred_flow": pf, "flow_match": pf == gf, "args_match": args_ok,
                                             "first_div": first, "terminated": bool(pf) and pf[-1] == "Terminate"})
    n_easy = 0
    for r in recs:
        rr = runs.get(r["idx"], [])
        if not rr:
            continue
        pr = sum(x["flow_match"] and x["args_match"] for x in rr) / len(rr)
        lab = "easy" if pr >= tau else "hard"
        n_easy += lab == "easy"
        r["probe"][tag] = {"n": len(rr), "pass_rate": round(pr, 3), "flow_rate": round(sum(x["flow_match"] for x in rr) / len(rr), 3),
                           "label": lab, "tau": tau, "runs": rr}
    tmp = os.path.join(run, "traces.jsonl.tmp")
    with open(tmp, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, os.path.join(run, "traces.jsonl"))
    probed = sum(1 for r in recs if tag in r["probe"])
    print(f"{tag}: probed {probed}/{len(recs)}, easy {n_easy}, hard {probed - n_easy}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "score"])
    ap.add_argument("--run", default="data/geoquest/run1")
    ap.add_argument("--tag", default="exp8_qwen35_9b")
    ap.add_argument("--tau", type=float, default=2 / 3)
    a = ap.parse_args()
    export(a.run) if a.cmd == "export" else score(a.run, a.tag, a.tau)
