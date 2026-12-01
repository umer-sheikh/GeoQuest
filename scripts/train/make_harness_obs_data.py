"""Rewrite OEA conversations so tool observations look exactly like what the eval harness feeds
the model (tool_server/tf_eval/tool_inferencer/base_inferencer.py):

    gold data : "OBSERVATION:\\n<text>\\nPlease summarize the model outputs and answer my first question."
    harness   : "OBSERVATION:\\n<ToolName> model outputs: <text>\\nPlease summarize the model outputs and answer my first question."

The tool name is taken from the preceding assistant turn (every OEA turn has at most one action).
Training data normally uses the gold format, so at evaluation time every observation differs in this prefix.

usage: python scripts/train/make_harness_obs_data.py data/test.json data/test_harness_obs.json
"""
import json
import sys

HEAD = "OBSERVATION:\n"


def convert(sample):
    conv = [dict(t) for t in sample["conversation"]]
    tool = None
    n = 0
    for t in conv:
        if t["from"] == "gpt":
            try:
                acts = json.loads(t["value"]).get("actions") or []
            except Exception:
                acts = []
            tool = acts[0]["name"] if acts else None
        elif t["value"].startswith(HEAD) and tool:
            body = t["value"][len(HEAD):]
            if not body.startswith(f"{tool} model outputs: "):
                t["value"] = f"{HEAD}{tool} model outputs: {body}"
                n += 1
    return {**sample, "conversation": conv}, n


def main(src, dst):
    data = json.load(open(src))
    out, total = [], 0
    for s in data:
        c, n = convert(s)
        out.append(c)
        total += n
    json.dump(out, open(dst, "w"), ensure_ascii=False, indent=1)
    print(f"{len(out)} samples, {total} observations rewritten -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
