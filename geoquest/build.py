"""M. Dataset Builder: old train (diverse subset via D's query clusters) + GeoQuest traces -> SFT file.

Observations are rewritten to the harness format ("<Tool> model outputs: ...") unless --raw_obs
(runs 1-2 of the report; later runs keep the train.json format).

  python -m geoquest.build --run data/geoquest/run1 --n_train 3500 --name gq1_cont_exp8
  # later, with probe flags:  --ref exp8_qwen35_9b --n_easy 500 --n_hard 2000
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geoquest.common import GQ, PREP, TRAIN, add_image_list, load, read_jsonl  # noqa: E402
from scripts.train.make_harness_obs_data import convert  # noqa: E402


def diverse_train(n, seed):
    """Round-robin over D's train query clusters: one sample per cluster, then a second, ..."""
    mem = json.load(open(os.path.join(PREP, "memory_seed.json")))
    rng = random.Random(seed)
    clusters = [list(c["idx"]) for g in mem["groups"] for c in g["clusters"]]
    for c in clusters:
        rng.shuffle(c)
    rng.shuffle(clusters)
    out, r = [], 0
    while len(out) < n:
        added = False
        for c in clusters:
            if r < len(c):
                out.append(c[r]); added = True
                if len(out) >= n:
                    break
        if not added:
            break
        r += 1
    return out


def _flow(s):
    names = []
    for t in s["conversation"]:
        if t["from"] == "gpt":
            try:
                names += [a["name"] for a in json.loads(t["value"])["actions"] if a["name"] != "Terminate"]
            except Exception:
                pass
    return tuple(n for i, n in enumerate(names) if i == 0 or names[i - 1] != n)


def flow_matched_train(tr, n_img, n_gis, dup_2img, keep_all, seed):
    """FINAL_2 anchor: single-image train samples drawn with weight ~ test share of their (run-collapsed) tool flow
    (floor for flows test does not use); flows in keep_all are kept whole; n_gis random GIS samples; 2-image samples
    repeated dup_2img times. Uses test tool-flow names only."""
    from geoquest.common import TEST
    rng = random.Random(seed)
    te = {}
    for s in load(TEST):
        if len(s.get("images") or []) == 1:
            f = _flow(s); te[f] = te.get(f, 0) + 1
    img = [s for s in tr if len(s.get("images") or []) == 1]
    gis = [s for s in tr if not s.get("images")]
    two = [s for s in tr if len(s.get("images") or []) == 2]
    keep = [s for s in img if _flow(s) in keep_all]
    rest = [s for s in img if _flow(s) not in keep_all]
    w = [te.get(_flow(s), 0) + 0.3 for s in rest]
    cnt = {}
    for s in rest:
        cnt[_flow(s)] = cnt.get(_flow(s), 0) + 1
    w = [x / cnt[_flow(s)] for x, s in zip(w, rest)]          # weight per flow, spread over its samples
    k = max(n_img - len(keep), 0)
    picked, pool, wt = [], list(range(len(rest))), list(w)
    import numpy as np
    p = np.array(wt) / sum(wt)
    idx = np.random.default_rng(seed).choice(len(rest), size=min(k, len(rest)), replace=False, p=p)
    picked = [rest[i] for i in idx]
    rng.shuffle(gis)
    return keep + picked + gis[:n_gis] + two * dup_2img


BAD_RAD = r"^is the \w[\w -]* on the |^position in (the )?image$|^touching or overlapping"


def bad_gq(r, no_box_area=False):
    """FINAL_2 filter for older GeoQuest runs: collapsed RAD templates, colour answers to non-colour attributes,
    single-image questions about pre/post or before/after."""
    import re
    s = r["sample"]
    q = r["query"].lower()
    if no_box_area and re.search(r"\bbox (?:area|footprint)|bounding[- ]?box area|area of (?:its|the|their) (?:bounding )?box", q):     # run 7
        return True
    if len(s.get("images") or []) == 1 and re.search(r"\b(pre|post)[- ]?(event|disaster|storm|flood|image)|\bbefore\b|\bafter\b", q):
        return True
    conv = s["conversation"]
    for i, t in enumerate(conv):
        if t["from"] != "gpt":
            continue
        try:
            a = json.loads(t["value"])["actions"][0]
        except Exception:
            continue
        if a["name"] == "RegionAttributeDescription":
            att = str(a["arguments"].get("attribute", "")).lower()
            if re.search(BAD_RAD, att) and not re.search(r"\bon the\b|\bwhere\b|\btouch|\boverlap|\bquadrant|\bcorner", q):
                return True
            obs = conv[i + 1]["value"].split("\n")[1].strip(" .").lower() if i + 1 < len(conv) and "\n" in conv[i + 1]["value"] else ""
            if not re.search(r"colou?r", att) and re.fullmatch(r"(white|black|gr[ae]y|red|blue|green|yellow|brown|orange|silver)", obs):
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", default=["data/geoquest/run1"])
    ap.add_argument("--n_train", type=int, default=3500, help="-1 = all train")
    ap.add_argument("--ref", default="", help="reference-model tag for easy/hard selection (empty = all GeoQuest)")
    ap.add_argument("--n_easy", type=int, default=0)
    ap.add_argument("--n_hard", type=int, default=0)
    ap.add_argument("--hard_by", choices=["label", "flow"], default="label",
                    help="label = flow+args match (probe label); flow = reference model picked a different tool flow")
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--image_list", action="store_true", help="append 'Images: img_1[, img_2]' to the question (eval with OEA_IMAGE_LIST=1)")
    ap.add_argument("--no_recovery", action="store_true", help="drop GeoQuest traces with a recovery step")
    ap.add_argument("--train_all_2img", action="store_true", help="always include every 2-image (ChangeDetection) train sample")
    ap.add_argument("--raw_obs", action="store_true", help="keep train.json observation format (Exp-8 recipe, no harness prefix)")
    ap.add_argument("--min_tools", type=int, default=0, help="drop GeoQuest traces with fewer tool calls (Terminate not counted)")
    ap.add_argument("--max_images", type=int, default=0, help="keep only GeoQuest traces with at most this many images (0 = any)")
    ap.add_argument("--train_flow_match", type=int, default=0, help="FINAL_2: n single-image train samples matched to the test flow mix")
    ap.add_argument("--n_gis", type=int, default=1000)
    ap.add_argument("--dup_2img", type=int, default=2)
    ap.add_argument("--filter_old", action="store_true", help="drop collapsed-RAD / colour-misuse / pre-post GQ traces (runs 6-7)")
    ap.add_argument("--no_box_area", action="store_true", help="with --filter_old: also drop bounding-box-area questions (run 7)")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    recs = []
    for run in [r for r in a.run if r != "none"]:   # "dir" or "dir:KIND" (keep only that scene kind); "...@N" = min N tools; "none" = train only
        run, _, mt = run.partition("@")
        d, _, kind = run.partition(":")
        rr = [r for r in read_jsonl(os.path.join(d, "traces.jsonl")) if not kind or r["scene"]["kind"] == kind]
        if mt:
            rr = [r for r in rr if sum(t != "Terminate" for t in r["flow"]) >= int(mt)]
        if a.filter_old:
            n0 = len(rr); rr = [r for r in rr if not bad_gq(r, a.no_box_area)]
            print(f"{d}: filter_old dropped {n0 - len(rr)} of {n0}")
        recs += rr
    if a.no_recovery:
        recs = [r for r in recs if not r.get("recovery")]
    if a.min_tools:
        recs = [r for r in recs if sum(t != "Terminate" for t in r["flow"]) >= a.min_tools]
    if a.max_images:
        recs = [r for r in recs if len(r["sample"].get("images") or []) <= a.max_images]
    if a.ref:
        pr = [(r, r["probe"].get(a.ref)) for r in recs]
        if a.hard_by == "flow":
            easy = [r for r, p in pr if p and p["flow_rate"] >= p["tau"]]
            hard = [r for r, p in pr if p and p["flow_rate"] < p["tau"]]
        else:
            easy = [r for r, p in pr if p and p["label"] == "easy"]
            hard = [r for r, p in pr if p and p["label"] == "hard"]
        rng.shuffle(easy); rng.shuffle(hard)
        recs = easy[: a.n_easy] + hard[: a.n_hard]
    gq = [r["sample"] for r in recs]
    tr = load(TRAIN)
    by = {f"train_{s['idx']}": s for s in tr}
    if a.train_flow_match:
        keep_all = {("TextToBbox", "RegionAttributeDescription"), ("TextToBbox", "Calculator", "RegionAttributeDescription"),
                    ("SegmentObjectPixels", "Calculator")}
        old = flow_matched_train(tr, a.train_flow_match, a.n_gis, a.dup_2img, keep_all, a.seed)
    elif a.n_train < 0:
        old = tr
    else:
        ids = diverse_train(a.n_train, a.seed)
        if a.train_all_2img:
            ids = list(dict.fromkeys(ids + [f"train_{s['idx']}" for s in tr if len(s.get("images") or []) == 2]))
        old = [by[i] for i in ids]
    data = list(old + gq) if a.raw_obs else [convert(s)[0] for s in old + gq]
    if a.image_list:
        data = [add_image_list(s) for s in data]
    rng.shuffle(data)
    out = os.path.join(GQ, "sft", f"{a.name}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(data, open(out, "w"), ensure_ascii=False)
    meta = {"name": a.name, "runs": a.run, "n_train": len(old), "n_geoquest": len(gq), "ref": a.ref,
            "n_easy": a.n_easy, "n_hard": a.n_hard, "hard_by": a.hard_by, "raw_obs": a.raw_obs, "image_list": a.image_list, "no_recovery": a.no_recovery, "min_tools": a.min_tools, "max_images": a.max_images, "total": len(data), "train_idx": [s["idx"] for s in old],
            "gq_idx": [r["idx"] for r in recs]}
    json.dump(meta, open(out.replace(".json", "_meta.json"), "w"))
    print(f"{out}: {len(old)} train + {len(gq)} GeoQuest = {len(data)}")


if __name__ == "__main__":
    main()
