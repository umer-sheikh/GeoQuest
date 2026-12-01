"""B + E + observation bank + query-kind catalogue + dedup indexes (offline).

Reads train (all parts) and test (questions only: query-kind catalogue as analogy prior and the
near-duplicate index; never routes, answers or observations).
Outputs in data/geoquest/prep/:
  train_keys.jsonl, train_q_emb.npy        B keys for all train traces
  obs_formats.json, errors.json            B observation formats + error strings
  scene_stats.json                         E
  obs_bank.json                            donor observations from train
  query_kinds.json, query_kinds_emb.npy    analogy catalogue (train + test question kinds)
  test_q_emb.npy                           near-duplicate filter only
"""
import collections
import json
import os
import random
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geoquest.common import (PREP, TEST, TRAIN, fmt_flow, load, motif_of, question_of,  # noqa: E402
                             source_of, steps_of, write_json)
from geoquest.contracts import scene_kind  # noqa: E402

GSD_RE = re.compile(r"GSD[^0-9]{0,25}([0-9]*\.?[0-9]+)", re.I)
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
BANK_KEY = {"TextToBbox": "text", "CountGivenObject": "text", "SegmentObjectPixels": "text",
            "RegionAttributeDescription": "attribute", "ChangeDetection": "text", "GoogleSearch": "query",
            "AddPoisLayer": "layer_name", "AddIndexLayer": "index_type", "ComputeIndexChange": "index_type"}

ERRORS = {
    "DET": ["Error in {tool}: no objects matching '{text}' were found", "Error in {tool}: detection returned no boxes"],
    "CNT": ["Error in {tool}: no objects matching '{text}' were found"],
    "DESC": ["Error in {tool}: could not process the requested region"],
    "CHG": ["Error in {tool}: pre and post images could not be aligned"],
    "MATH": ["Error in calculator: invalid syntax", "Error in Solver: name 'x' is not defined"],
    "VIS": ["Error in {tool}: invalid bbox format"],
    "SEARCH": ["Error in GoogleSearch: no results"],
    "GetAreaBoundary": ["Error in GetAreaBoundary: area not found"],
    "AddPoisLayer": ["Saved 0 features to '{layer}' in gpkg_1"],
    "ComputeDistance": ["Error in ComputeDistance: one of the layers is empty"],
    "AddIndexLayer": ["Error in AddIndexLayer: no cloud-free imagery for the requested period"],
}


def main():
    random.seed(0)
    from geoquest.embed import Embedder
    emb = Embedder()
    tr, te = load(TRAIN), load(TEST)

    # ---------------- B: train keys + embeddings
    qs = [question_of(s) for s in tr]
    qe = emb(qs).astype(np.float16)
    np.save(os.path.join(PREP, "train_q_emb.npy"), qe)
    with open(os.path.join(PREP, "train_keys.jsonl"), "w") as f:
        for i, s in enumerate(tr):
            fl = [t for t, _, _ in steps_of(s)]
            f.write(json.dumps({"idx": f"train_{s['idx']}", "row": i, "flow": fmt_flow(fl),
                                "motif": fmt_flow(motif_of(fl)), "type": s.get("type"),
                                "source": source_of(s), "kind": scene_kind(s)}) + "\n")

    # ---------------- B: observation formats (3 examples per tool) + errors
    fmts = collections.defaultdict(list)
    for s in tr:
        for t, a, o in steps_of(s):
            if o and len(fmts[t]) < 3 and o not in fmts[t]:
                fmts[t].append(o[:400])
    write_json(os.path.join(PREP, "obs_formats.json"), fmts)
    write_json(os.path.join(PREP, "errors.json"), ERRORS)

    # ---------------- E: scene stats
    stats = {"IMG": collections.defaultdict(lambda: {"n": 0, "images": [], "objects": collections.Counter(), "gsd": collections.Counter()}),
             "IMG2": collections.defaultdict(lambda: {"n": 0, "images": []}),
             "GIS": {"areas": collections.Counter(), "years": collections.Counter(), "n": 0},
             "TIF": {"images": [], "n": 0}}
    for s in tr:
        k = scene_kind(s); q = question_of(s); st = steps_of(s)
        if k in ("IMG", "IMG2"):
            e = stats[k][source_of(s)]; e["n"] += 1
            if len(e["images"]) < 200:
                e["images"].append([os.path.basename(x) for x in s["images"]])
            if k == "IMG":
                for t, a, _ in st:
                    if t in ("TextToBbox", "CountGivenObject", "SegmentObjectPixels") and isinstance(a.get("text"), str):
                        e["objects"][a["text"].lower()] += 1
                    if t == "ObjectDetection":
                        e["objects"]["(any objects)"] += 1
                m = GSD_RE.search(q)
                if m:
                    e["gsd"][m.group(1)] += 1
        elif k == "GIS":
            stats["GIS"]["n"] += 1
            for t, a, _ in st:
                if t == "GetAreaBoundary" and isinstance(a.get("area"), str):
                    stats["GIS"]["areas"][a["area"]] += 1
                if t == "AddIndexLayer" and a.get("year"):
                    stats["GIS"]["years"][a["year"]] += 1
        else:
            stats["TIF"]["n"] += 1
            if len(stats["TIF"]["images"]) < 300:
                stats["TIF"]["images"].append(os.path.basename(s["images"][0]))
    out = {"IMG": {}, "IMG2": {}, "GIS": {}, "TIF": stats["TIF"]}
    for k in ("IMG", "IMG2"):
        for src, e in stats[k].items():
            d = {"n": e["n"], "images": e["images"]}
            if k == "IMG":
                d["objects"] = dict(e["objects"].most_common(25))
                d["gsd"] = dict(e["gsd"].most_common(15))
            out[k][src] = d
    out["GIS"] = {"n": stats["GIS"]["n"], "areas": [a for a, _ in stats["GIS"]["areas"].most_common(1500)],
                  "years": dict(stats["GIS"]["years"])}
    out["kind_counts"] = dict(collections.Counter(scene_kind(s) for s in tr))
    write_json(os.path.join(PREP, "scene_stats.json"), out)

    # ---------------- donor observation bank (train only)
    bank = collections.defaultdict(lambda: collections.defaultdict(list))
    pool = collections.defaultdict(list)
    for s in tr:
        src = source_of(s)
        for t, a, o in steps_of(s):
            if not o or t in ("Terminate",):
                continue
            key = BANK_KEY.get(t)
            kv = str(a.get(key, "")).lower() if key else ""
            if kv and len(bank[t][kv]) < 15:
                bank[t][kv].append({"obs": o[:1500], "args": a, "source": src})
            if len(pool[t]) < 400:
                pool[t].append({"obs": o[:1500], "args": a, "source": src})
    write_json(os.path.join(PREP, "obs_bank.json"), {"by_key": bank, "pool": pool, "key_arg": BANK_KEY})

    # ---------------- query-kind catalogue (train + test questions; analogy prior only)
    allq = [(question_of(s), "train", scene_kind(s)) for s in tr] + [(question_of(s), "test", scene_kind(s)) for s in te]
    tq = emb([q for q, sp, _ in allq if sp == "test"]).astype(np.float16)
    np.save(os.path.join(PREP, "test_q_emb.npy"), tq)
    E = np.concatenate([qe.astype(np.float32), tq.astype(np.float32)])
    order = list(range(len(allq)))
    random.shuffle(order)
    cents, members = [], []
    for i in order:
        if cents:
            sims = np.asarray(cents) @ E[i]
            j = int(sims.argmax())
            if sims[j] >= 0.82:
                members[j].append(i)
                continue
        cents.append(E[i]); members.append([i])
    kinds = []
    for c, mem in zip(cents, members):
        sp = {allq[i][1] for i in mem}
        kc = collections.Counter(allq[i][2] for i in mem)
        ex = [allq[i][0] for i in mem[:3]]
        kinds.append({"size": len(mem), "n_test": sum(allq[i][1] == "test" for i in mem),
                      "seen": "both" if len(sp) == 2 else next(iter(sp)), "kind": kc.most_common(1)[0][0],
                      "examples": [NUM_RE.sub("N", x)[:300] for x in ex]})
    np.save(os.path.join(PREP, "query_kinds_emb.npy"), np.asarray(cents, dtype=np.float16))
    write_json(os.path.join(PREP, "query_kinds.json"), kinds)
    print("train keys", len(tr), "query kinds", len(kinds),
          "test-touching kinds", sum(k["seen"] != "train" for k in kinds))


if __name__ == "__main__":
    main()
