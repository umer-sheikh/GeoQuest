"""Self-test of the replay cache (no model, no tools).

oracle : replay every reference call unchanged -> all served, observation text identical
benign : same calls written differently (own layer names, case, spacing, key order,
         dropped defaults, equivalent arithmetic, dropped handles) -> all served
wrong  : semantically different arguments -> must miss (and block dependent calls)

usage: python scripts/eval/verify_replay.py data/test.json
"""
import collections
import copy
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from tool_server.tool_workers.cache_manager.replay_cache_manager import SampleReplay  # noqa: E402

LAYER_KEYS = ("layer_name", "diff_layer_name", "src_layer", "tar_layer", "layer1_name", "layer2_name")


def own(name):
    m = re.fullmatch(r"(.*)_to_(.*)_distances", name)
    return f"my_{m.group(1)}_to_my_{m.group(2)}_distances" if m else "my_" + name


def benign(name, a):
    for k in LAYER_KEYS:
        if isinstance(a.get(k), str):
            a[k] = own(a[k])
    if isinstance(a.get("layers"), list):
        a["layers"] = [own(x) for x in a["layers"]]
    for k in ("area", "text", "attribute"):
        if isinstance(a.get(k), str):
            a[k] = "  " + a[k].upper() + " "
    if isinstance(a.get("query"), dict):
        a["query"] = {k.upper(): v.upper() if isinstance(v, str) else v for k, v in reversed(list(a["query"].items()))}
    if isinstance(a.get("index_type"), str):
        a["index_type"] = a["index_type"].lower()
    for k in ("year", "month"):
        if a.get(k) is not None:
            a[k] = str(a[k])
    for k, d in (("top1", False), ("flag", False), ("buffer_m", 0)):
        if a.get(k) == d:
            a.pop(k)
    if isinstance(a.get("bbox"), str):
        a["bbox"] = "[" + ", ".join(re.findall(r"-?\d+(?:\.\d+)?", a["bbox"])) + "]"
    if name == "Calculator":
        e = a["expression"]
        a["expression"] = f"0 + ({e}) * 1" if "," not in e else " " + e.replace(",", " , ") + " "
    if name == "ChangeDetection":
        a["text"] = "Please tell me: " + a["text"]
    for k in ("gpkg", "image", "pre_image", "post_image", "geotiff", "out_file"):
        a.pop(k, None)
    return dict(reversed(list(a.items())))


def wrong(name, a):
    if isinstance(a.get("query"), dict):
        a["query"] = {"amenity": "zzz_nonexistent"}
    if "year" in a:
        a["year"] = int(a["year"]) - 7
    if "area" in a:
        a["area"] = "Atlantis"
    if name in ("TextToBbox", "CountGivenObject", "SegmentObjectPixels", "ChangeDetection"):
        a["text"] = "unicorn spaceship"
    if name == "Calculator":
        a["expression"] = f"({a['expression']}) + 1"
    if name == "Solver":
        a["command"] = a["command"] + "\n# changed\nx = 1"
    if name == "GoogleSearch":
        a["query"] = "population of the moon colony"
    if name == "RegionAttributeDescription":
        a["bbox"] = "(1, 2, 3, 4)"
    return a


def run(data, perturb):
    how = collections.Counter()
    total = served = text_diff = 0
    for s in data:
        r = SampleReplay(s["conversation"])
        for e in [copy.deepcopy(x) for x in r.entries]:
            args = perturb(e["name"], copy.deepcopy(e["args"])) if perturb else e["args"]
            res, h = r.call(e["name"], args)
            total += 1
            how[h.split("(")[0]] += 1
            if res["error_code"] == 0:
                served += 1
                if perturb is None and res["text"] != e["obs"]:
                    text_diff += 1
    return total, served, text_diff, how


if __name__ == "__main__":
    data = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "data/test.json"))
    for label, p in (("oracle", None), ("benign", benign), ("wrong", wrong)):
        total, served, text_diff, how = run(data, p)
        print(f"{label:7s} calls={total} served={served} ({100 * served / total:.2f}%) "
              f"text_diff={text_diff} match={dict(how)}")
