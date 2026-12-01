"""Markdown tables of the paper's metrics for runs of scripts/eval/final_eval.sh.

  python scripts/eval/final_summary.py <tag>[=<label>] ...

Reads tool_server/tf_eval/results/final/<tag>_{step,e2e}.json (official evaluate_function output)
and <tag>_replay_stats.txt, and prints the step-by-step table, the end-to-end table and the
replay outcome table, with the paper's numbers (OpenEarthAgent 4B, live tools, gpt-4o-mini judge)
as the first row.
"""
import json
import os
import re
import sys

R = "tool_server/tf_eval/results/final"
PAPER_STEP = [99.51, 97.18, 96.08, 62.10, 83.64]
PAPER_E2E = [58.30, 56.76, 51.18, 98.52, 67.75, 67.24, 72.71, 45.26, 75.86]


def row(label, vals):
    return f"| {label} | " + " | ".join("-" if v is None else f"{v:.2f}" for v in vals) + " |"


def load(tag, mode):
    p = f"{R}/{tag}_{mode}.json"
    return json.load(open(p))["metrics"] if os.path.exists(p) else None


def main(args):
    runs = [a.split("=", 1) if "=" in a else (a, a) for a in args]
    print("### Step-by-step (reference history in, next action scored)\n")
    print("| Model | Inst. | Tool. | ArgN. | ArgV. | Summ. |\n|---|---|---|---|---|---|")
    print(row("Paper: OpenEarthAgent 4B (gpt-4o-mini judge)", PAPER_STEP))
    for tag, label in runs:
        m = load(tag, "step")
        print(row(label, [m[k] for k in ("inst_acc", "tool_acc", "arg_acc1", "arg_acc2", "answer_acc")]
                  if m else [None] * 5))
    print("\n### End-to-end (model plans and calls tools until Terminate)\n")
    print("| Model | Per. | Op. | Logic. | GIS. | AnyOr. | SameO. | Uni. | Ans. | Gen. |\n"
          "|---|---|---|---|---|---|---|---|---|---|")
    print(row("Paper: OpenEarthAgent 4B (live tools, gpt-4o-mini judge)", PAPER_E2E))
    for tag, label in runs:
        m = load(tag, "e2e")
        print(row(label, [m["perception_f1"], m["operation_f1"], m["logic_f1"], m["gis_f1"],
                          100 * m["all_tools_called_any_order"], 100 * m["all_tools_called_same_order"],
                          100 * m["all_tools_called_unique"], m["answer_acc"], m["answer_acc_w_gen"]]
                  if m else [None] * 9))
    print("\n### Tool calls in the e2e runs (replay cache outcome)\n")
    print("| Model | Tool calls | Served from cache | Real tool on miss (Calc./Solver) | Miss (tool error) | Other errors | Avg. steps |\n"
          "|---|---|---|---|---|---|---|")
    for tag, label in runs:
        p, m = f"{R}/{tag}_replay_stats.txt", load(tag, "e2e")
        if not os.path.exists(p):
            continue
        t = open(p).read()
        g = lambda k: re.search(rf"{k}=(\d+) \(([\d.]+)%\)", t)
        calls = re.search(r"tool_calls=(\d+)", t).group(1)
        other = sum(int(g(k).group(1)) for k in ("dependency", "harness", "model error") if g(k))
        cell = lambda k: f"{g(k).group(1)} ({g(k).group(2)}%)" if g(k) else "0"
        print(f"| {label} | {calls} | {cell('served')} | {cell('computed')} | {cell('miss')} | {other} | "
              f"{m['avg_steps_taken']:.2f} |")


if __name__ == "__main__":
    main(sys.argv[1:])
