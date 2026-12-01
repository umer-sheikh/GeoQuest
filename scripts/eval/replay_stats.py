"""Replay-cache statistics of an e2e checkpoint (report next to the official metrics).

served   : answered from the cache (key / any / code / calc_exact / calc_value / fuzzy)
computed : cache miss answered by running the real tool (Calculator / Solver)
miss     : no recorded call matches (args_mismatch / tool_not_in_reference)
dependency / harness / model error : blocked by missing layer/boundary, by the harness'
           own input checks (e.g. image tool on a sample without image), or invalid call

usage: python scripts/eval/replay_stats.py tool_server/tf_eval/results/infer/<tag>_replay_ckpt.jsonl
"""
import collections
import json
import sys

GROUP = {"key": "served", "any": "served", "code": "served", "calc_exact": "served", "calc_value": "served",
         "fuzzy": "served", "calc_computed": "computed", "solver_computed": "computed", "solver_error": "model error", "args_mismatch": "miss", "tool_not_in_reference": "miss",
         "missing_dependency": "dependency", "unknown_tool": "model error", "calc_error": "model error"}
ORDER = ["served", "computed", "miss", "dependency", "harness", "model error"]

total = collections.Counter()
per_tool = collections.defaultdict(collections.Counter)
samples = 0
for line in open(sys.argv[1]):
    res = json.loads(line)["results"]["results"]
    samples += 1
    for cfg, resp in zip(res["tool_cfg"], res["tool_response"]):
        if not cfg or not resp:
            continue
        how = resp.get("replay_match", "harness").split("(")[0]
        group = GROUP.get(how, "harness")
        total[group] += 1
        per_tool[cfg[0]["API_name"]][group] += 1

n = sum(total.values())
print(f"samples={samples} tool_calls={n}")
print("  " + "  ".join(f"{g}={total[g]} ({100 * total[g] / max(n, 1):.1f}%)" for g in ORDER))
print(f"\n{'tool':28s}" + "".join(f"{g:>12s}" for g in ORDER))
for tool, c in sorted(per_tool.items(), key=lambda x: -sum(x[1].values())):
    print(f"{tool:28s}" + "".join(f"{c[g]:12d}" for g in ORDER))
