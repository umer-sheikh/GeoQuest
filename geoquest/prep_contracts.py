"""A (offline): mine argument conventions + frequent/diverse representatives from train AND test.

Only per-tool argument keys/values are read from test (never routes, questions, answers or
observations). Output: data/geoquest/prep/contracts.json, test_only_patterns.md
"""
import argparse
import collections
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geoquest.common import PREP, TEST, TRAIN, load, steps_of, write_json  # noqa: E402
from geoquest.contracts import TOOLS  # noqa: E402

EXPR_ARGS = {("Calculator", "expression"), ("Solver", "command"), ("Plot", "command")}
OBJ_ARGS = {("TextToBbox", "text"), ("CountGivenObject", "text"), ("SegmentObjectPixels", "text")}
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def norm(v):
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v.strip().lower())
    if isinstance(v, float):
        return round(v, 3)
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True, ensure_ascii=False)
    return v


def vtype(vals):
    ts = collections.Counter(type(v).__name__ for v in vals)
    t = ts.most_common(1)[0][0]
    if t in ("int", "float") and "float" in ts:
        return "float"
    return {"str": "str", "int": "int", "float": "float", "bool": "bool", "dict": "dict", "list": "list"}.get(t, "str")


def shape(expr):
    s = NUM_RE.sub("n", str(expr))
    return re.sub(r"\s+", "", s)[:160]


def seen_tag(srcs):
    return "both" if len(srcs) == 2 else next(iter(srcs))


def greedy_groups(values, counts, emb, thr):
    """values sorted by count desc -> list of groups [(rep_value, [members])]."""
    cents, groups = [], []
    for i, v in enumerate(values):
        if cents:
            sims = np.stack(cents) @ emb[i]
            j = int(sims.argmax())
            if sims[j] >= thr:
                groups[j][1].append(i)
                continue
        cents.append(emb[i]); groups.append((i, [i]))
    return groups


def pick_reps(values, counts, srcs, groups, k, reserve):
    """Most frequent value of each group, largest groups first; `reserve` slots kept for groups
    whose members are seen only (or mostly) in the other split, so rare distinct forms survive."""
    gsz = [(sum(counts[m] for m in mem), rep, mem) for rep, mem in groups]
    gsz.sort(key=lambda x: -x[0])
    main = gsz[: max(1, k - reserve)]
    rest = [g for g in gsz[len(main):] if any("test" in srcs[m] and "train" not in srcs[m] for m in g[2])]
    rest += [g for g in gsz[len(main):] if g not in rest]
    chosen = main + rest[: k - len(main)]
    out = []
    for size, rep, mem in chosen:
        s = set().union(*[srcs[m] for m in mem])
        out.append({"value": values[rep], "count": counts[rep], "group_size": size, "seen": seen_tag(s)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k_rep", type=int, default=10)
    ap.add_argument("--s_rep", type=float, default=0.8)
    ap.add_argument("--n_obj_vocab", type=int, default=80)
    ap.add_argument("--n_poi_vocab", type=int, default=200)
    a = ap.parse_args()

    calls = collections.defaultdict(lambda: collections.defaultdict(list))  # tool -> key -> [(value, split)]
    ncalls = collections.Counter()
    poi_pairs = collections.Counter(); poi_src = collections.defaultdict(set)
    for split, path in (("train", TRAIN), ("test", TEST)):
        for s in load(path):
            for t, args, _ in steps_of(s):
                if t not in TOOLS or t == "Terminate":
                    continue
                ncalls[(t, split)] += 1
                for k, v in args.items():
                    calls[t][k].append((v, split))
                if t == "AddPoisLayer" and isinstance(args.get("query"), dict) and args.get("layer_name"):
                    key = (args["layer_name"], json.dumps(args["query"], sort_keys=True))
                    poi_pairs[key] += 1; poi_src[key].add(split)

    # values that need embedding-based grouping
    from geoquest.embed import Embedder
    emb_model = Embedder()

    C = {}
    test_only = []
    for t in TOOLS:
        if t == "Terminate":
            C[t] = {"args": {"ans": {"required": 1.0, "type": "str", "seen": "both"}}}
            continue
        n = ncalls[(t, "train")] + ncalls[(t, "test")]
        spec = {}
        for k, lst in calls[t].items():
            vals = [v for v, _ in lst]
            ent = {"required": round(len(lst) / max(n, 1), 3), "type": vtype(vals),
                   "seen": seen_tag({sp for _, sp in lst})}
            cnt = collections.Counter(); src = collections.defaultdict(set); orig = {}
            for v, sp in lst:
                nv = norm(v); cnt[nv] += 1; src[nv].add(sp); orig.setdefault(nv, v)
            ent["n_distinct"] = len(cnt)
            if ent["type"] in ("int", "float"):
                nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
                ent["range"] = [min(nums), max(nums)]
            if len(cnt) <= 12 and ent["type"] != "float":
                ent["closed"] = [orig[x] for x, _ in cnt.most_common()]
                ent["closed_seen"] = {str(orig[x]): seen_tag(src[x]) for x in cnt}
            elif (t, k) in EXPR_ARGS:
                sc = collections.Counter(); ss = collections.defaultdict(set); sx = {}
                for v, sp in lst:
                    sh = shape(v); sc[sh] += 1; ss[sh].add(sp); sx.setdefault(sh, v)
                ent["representatives"] = [{"value": sx[h], "shape": h, "count": c, "seen": seen_tag(ss[h])}
                                          for h, c in sc.most_common(a.k_rep)]
                ent["n_shapes"] = len(sc)
            elif ent["type"] in ("str", "dict", "list") or ent["type"] in ("int", "float"):
                keys = [x for x, _ in cnt.most_common()]
                texts = [str(x) for x in keys]
                e = emb_model(texts)
                groups = greedy_groups(keys, [cnt[x] for x in keys], e, a.s_rep)
                ent["representatives"] = pick_reps([orig[x] for x in keys], [cnt[x] for x in keys],
                                                   [src[x] for x in keys], groups, a.k_rep, reserve=2)
                ent["n_groups"] = len(groups)
            if (t, k) in OBJ_ARGS:
                ent["forms"] = obj_forms(cnt, orig, src)
            spec[k] = ent
            if ent["seen"] == "test":
                test_only.append(f"| {t} | {k} | argument key seen only in test |")
            for r in ent.get("representatives", []):
                if r["seen"] == "test":
                    test_only.append(f"| {t} | {k} | representative `{str(r['value'])[:60]}` |")
        C[t] = {"args": spec, "calls_train": ncalls[(t, "train")], "calls_test": ncalls[(t, "test")]}

    # object vocabulary (class names) for detection/count/segment text args
    oc = collections.Counter(); osrc = collections.defaultdict(set)
    for t, k in OBJ_ARGS:
        for v, sp in calls[t][k]:
            if isinstance(v, str) and 1 <= len(v.split()) <= 2:
                nv = norm(v); oc[nv] += 1; osrc[nv].add(sp)
    keys = [x for x, _ in oc.most_common()]
    e = emb_model(keys)
    groups = greedy_groups(keys, [oc[x] for x in keys], e, 0.9)
    vocab = pick_reps(keys, [oc[x] for x in keys], [osrc[x] for x in keys], groups, a.n_obj_vocab, reserve=8)
    C["_object_vocab"] = vocab
    # POI vocabulary: layer_name -> OSM tag query, frequent + diverse
    pk = [k for k, _ in poi_pairs.most_common()]
    e = emb_model([k[0].replace("_", " ") for k in pk])
    groups = greedy_groups(pk, [poi_pairs[k] for k in pk], e, 0.92)
    reps = pick_reps(pk, [poi_pairs[k] for k in pk], [poi_src[k] for k in pk], groups, a.n_poi_vocab, reserve=20)
    C["_poi_vocab"] = [{"layer_name": r["value"][0], "query": json.loads(r["value"][1]), "count": r["count"],
                        "seen": r["seen"]} for r in reps]

    write_json(os.path.join(PREP, "contracts.json"), C)
    with open(os.path.join(PREP, "test_only_patterns.md"), "w") as f:
        f.write("# Argument patterns taken only from test (tool-level prior)\n\n| Tool | Argument | What |\n|---|---|---|\n")
        f.write("\n".join(test_only) + "\n")
        f.write(f"\nObject vocabulary entries seen only in test: {sum(v['seen']=='test' for v in vocab)} of {len(vocab)}\n")
        f.write(f"POI vocabulary entries seen only in test: {sum(v['seen']=='test' for v in C['_poi_vocab'])} of {len(C['_poi_vocab'])}\n")
    print("tools", len(TOOLS), "test-only lines", len(test_only), "obj vocab", len(vocab), "poi vocab", len(C["_poi_vocab"]))


def obj_forms(cnt, orig, src):
    """Phrase forms with the object replaced by {obj}: 'the largest {obj}', '{obj}', 'white {obj}'..."""
    classes = {x for x in cnt if isinstance(x, str) and 1 <= len(x.split()) <= 2}
    fc = collections.Counter(); fs = collections.defaultdict(set)
    for x, c in cnt.items():
        if not isinstance(x, str):
            continue
        form = "{obj}" if x in classes else None
        if form is None:
            for cl in sorted(classes, key=len, reverse=True):
                if re.search(rf"\b{re.escape(cl)}\b", x):
                    form = re.sub(rf"\b{re.escape(cl)}\b", "{obj}", x, count=1)
                    break
        if form is None:
            continue
        form = NUM_RE.sub("<n>", form)
        fc[form] += c; fs[form] |= src[x]
    return [{"form": f, "count": c, "seen": seen_tag(fs[f])} for f, c in fc.most_common(15)]


if __name__ == "__main__":
    main()
