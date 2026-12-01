"""D (offline): seed the coverage memory with all train samples + build virtual groups."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geoquest.common import GQ, PREP, TRAIN, load, question_of  # noqa: E402
from geoquest.memory import Memory  # noqa: E402


def main():
    keys = [json.loads(l) for l in open(os.path.join(PREP, "train_keys.jsonl"))]
    emb = np.load(os.path.join(PREP, "train_q_emb.npy")).astype(np.float32)
    qs = [question_of(s) for s in load(TRAIN)]
    m = Memory()
    m.seed_train(keys, emb, qs)
    m.save(os.path.join(PREP, "memory_seed.json"))
    st = m.stats()
    print(st)
    # each train idx in exactly one flow and one cluster
    seen_f, seen_c = {}, {}
    for g in m.groups.values():
        for f in g["flows"].values():
            for i in f["idx"]:
                seen_f[i] = seen_f.get(i, 0) + 1
        for c in g["clusters"]:
            for i in c["idx"]:
                seen_c[i] = seen_c.get(i, 0) + 1
    assert len(seen_f) == len(keys) and max(seen_f.values()) == 1
    assert len(seen_c) == len(keys) and max(seen_c.values()) == 1
    rows = sorted(m.groups.values(), key=lambda g: -(g["train"]))
    with open(os.path.join(PREP, "memory_seed_report.md"), "w") as f:
        f.write(f"# Coverage memory seeded from train\n\n{st}\n\n| Group | Motif | Train | Flows | Query clusters |\n|---|---|---|---|---|\n")
        for g in rows:
            f.write(f"| {g['name']} | {g['motif']} | {g['train']} | {len(g['flows'])} | {len(g['clusters'])} |\n")
    print("ok: every train idx in exactly one flow and one cluster")


if __name__ == "__main__":
    main()
