"""D. Coverage Memory: motif group -> trace flow -> query cluster, with counts and idx.

Also: the D-gate (accept/reject), virtual groups (one family edit from a seeded group),
dynamic balancing, and the coverage summary that P gets in every call.
"""
import itertools
import json
import math
import os
import random
import threading

import numpy as np

from .common import FAMILY_TOOLS, PREP, family, fmt_flow, motif_of
from .contracts import check_flow

DEFAULT_CFG = {"T_motif": 300, "T_flow": 60, "T_query": 3, "S_query": 0.85, "T_new_flows": 10,
               "n_avoid_groups": 3, "n_avoid_flows": 3, "n_avoid_queries": 5, "n_needs": 3, "virtual_weight": 0.15, "recent_k": 10,
               "rebalance_every": 200}
FAMS = [f for f in FAMILY_TOOLS if f != "END"]
KINDS = ("IMG", "IMG2", "GIS", "TIF")


def group_name(i):
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


class Memory:
    def __init__(self, cfg=None):
        self.cfg = dict(DEFAULT_CFG, **(cfg or {}))
        self.groups = {}          # motif -> group dict
        self.emb = []             # list of np vectors (query cluster centroids are indices into this)
        self.lock = threading.RLock()
        self.recent = {}          # (kind) -> list of recent accepted queries
        self.virtual = {}         # motif -> {"kinds": [...], "from": motif}
        self.boost = {}           # motif -> multiplier (from L)
        self.batch_new_flows = {}
        self.accepted_since_rebalance = 0
        self.log = []

    # ------------------------------------------------------------------ structure
    def _group(self, motif):
        g = self.groups.get(motif)
        if g is None:
            g = {"name": group_name(len(self.groups)), "motif": motif, "train": 0, "synth": 0,
                 "flows": {}, "clusters": [], "kinds": {}}
            self.groups[motif] = g
        return g

    def _flow(self, g, flow):
        f = g["flows"].get(flow)
        if f is None:
            f = {"id": f"{g['name']}.{len(g['flows']) + 1}", "train": 0, "synth": 0, "idx": [], "T_flow": self.cfg["T_flow"]}
            g["flows"][flow] = f
        return f

    def _nearest_cluster(self, g, e):
        if not g["clusters"]:
            return None, -1.0
        C = np.stack([c["centroid"] for c in g["clusters"]])
        sims = C @ e
        j = int(sims.argmax())
        return j, float(sims[j])

    def add(self, idx, flow, emb, query, kind, synth):
        """Insert one sample (no gate)."""
        motif = fmt_flow(motif_of(flow.split("→")))
        g = self._group(motif)
        f = self._flow(g, flow)
        key = "synth" if synth else "train"
        g[key] += 1; f[key] += 1; f["idx"].append(idx)
        g["kinds"][kind] = g["kinds"].get(kind, 0) + 1
        j, s = self._nearest_cluster(g, emb)
        if j is None or s < self.cfg["S_query"]:
            g["clusters"].append({"id": f"{f['id']}.q{len(g['clusters']) + 1}", "centroid": emb.astype(np.float32),
                                  "count": 0, "idx": [], "flow": flow, "examples": [query[:200]]})
            j = len(g["clusters"]) - 1
        c = g["clusters"][j]
        c["count"] += 1; c["idx"].append(idx)
        if len(c["examples"]) < 2 and query[:200] not in c["examples"]:
            c["examples"].append(query[:200])
        return g, f, c

    def remove(self, idx):
        with self.lock:
            for g in self.groups.values():
                for fl, f in g["flows"].items():
                    if idx in f["idx"]:
                        f["idx"].remove(idx); f["synth"] -= 1; g["synth"] -= 1
                        for c in g["clusters"]:
                            if idx in c["idx"]:
                                c["idx"].remove(idx); c["count"] -= 1
                        return True
        return False

    # ------------------------------------------------------------------ seeding
    def seed_train(self, keys, emb, questions):
        for k, e, q in zip(keys, emb, questions):
            self.add(k["idx"], k["flow"], e.astype(np.float32), q, k["kind"], synth=False)
        self.build_virtual()

    def build_virtual(self, tries=60, seed=0):
        rng = random.Random(seed)
        seeded = [m for m in self.groups]
        for m in seeded:
            fam = m.split("→")
            body = fam[:-1]
            cands = set()
            for i in range(len(body)):
                for f in FAMS:                       # swap one family
                    if f != body[i]:
                        cands.add(tuple(body[:i] + [f] + body[i + 1:]))
                if len(body) > 1:                    # drop one step
                    cands.add(tuple(body[:i] + body[i + 1:]))
            for i in range(len(body) + 1):           # insert one family
                for f in FAMS:
                    cands.add(tuple(body[:i] + [f] + body[i:]))
            for c in cands:
                # collapse repeats
                cc = [x for j, x in enumerate(c) if j == 0 or c[j - 1] != x]
                motif = fmt_flow(cc + ["END"])
                if motif in self.groups or motif in self.virtual or not cc:
                    continue
                kinds = self._instantiable(cc, rng, tries)
                if kinds:
                    self.virtual[motif] = {"kinds": kinds, "from": m}

    @staticmethod
    def _instantiable(fams, rng, tries):
        ok = set()
        for _ in range(tries):
            flow = [rng.choice(FAMILY_TOOLS.get(f, [f])) for f in fams] + ["Terminate"]
            for k in KINDS:
                if k not in ok and check_flow(flow, k) is None:
                    ok.add(k)
            if len(ok) == len(KINDS):
                break
        return sorted(ok)

    # ------------------------------------------------------------------ gate
    def gate(self, flow, emb, query, kind, idx, dry=False):
        """Return (accepted: bool, info dict). On accept the sample is inserted (provisional)."""
        cfg = self.cfg
        motif = fmt_flow(motif_of(flow))
        fl = fmt_flow(flow)
        with self.lock:
            g = self.groups.get(motif)
            info = {"motif": motif, "flow": fl}
            if g is None and motif not in self.virtual and not cfg.get("allow_unseen"):   # FINAL_2 testflow: flow fixed by the test mix
                return self._rej(info, "motif", f"tool pattern {motif} is more than one edit from any known pattern")
            if g is not None and g["train"] + g["synth"] >= cfg["T_motif"]:
                return self._rej(info, "motif", f"group {g['name']} ({motif}) is full ({g['train'] + g['synth']} samples)")
            f = g["flows"].get(fl) if g else None
            if f is not None and f["synth"] >= f.get("T_flow", cfg["T_flow"]):
                return self._rej(info, "flow", f"flow {f['id']} ({fl}) already has {f['synth']} synthetic samples")
            if f is None and g is not None and self.batch_new_flows.get(motif, 0) >= cfg["T_new_flows"]:
                return self._rej(info, "flow", f"group {g['name']} already got {cfg['T_new_flows']} new flows this batch")
            if g is not None:
                j, s = self._nearest_cluster(g, emb)
                if j is not None and s >= cfg["S_query"] and g["clusters"][j]["count"] >= cfg["T_query"]:
                    return self._rej(info, "query", "query too close to an existing kind: " + g["clusters"][j]["examples"][0])
            if dry:
                return True, info
            new_flow = f is None
            g2, f2, c2 = self.add(idx, fl, emb, query, kind, synth=True)
            if new_flow:
                self.batch_new_flows[motif] = self.batch_new_flows.get(motif, 0) + 1
            self.virtual.pop(motif, None)
            self.recent.setdefault(kind, []).append(query)
            self.recent[kind] = self.recent[kind][-cfg["recent_k"]:]
            self.accepted_since_rebalance += 1
            if self.accepted_since_rebalance >= cfg["rebalance_every"]:
                self.rebalance()
            info.update(group=g2["name"], flow_id=f2["id"], cluster=c2["id"], decision="accept")
            self.log.append(info)
            return True, info

    def _rej(self, info, level, reason):
        info.update(decision="reject", level=level, reason=reason)
        self.log.append(info)
        return False, info

    def rebalance(self):
        cfg = self.cfg
        for g in self.groups.values():
            remaining = max(cfg["T_motif"] - g["train"] - g["synth"], 0)
            nf = max(len(g["flows"]), 1)
            for f in g["flows"].values():
                f["T_flow"] = max(10, math.ceil(remaining / nf) + f["synth"])
        q_rej = sum(1 for x in self.log[-400:] if x.get("level") == "query")
        if q_rej > 0.5 * min(len(self.log), 400) and cfg["T_query"] < 5:
            cfg["T_query"] += 1
        self.batch_new_flows = {}
        self.accepted_since_rebalance = 0

    # ------------------------------------------------------------------ coverage summary for P
    def summary(self, kind, rng):
        cfg = self.cfg
        with self.lock:
            gs = [g for g in self.groups.values() if g["kinds"].get(kind)]
            full = sorted([g for g in gs if g["train"] + g["synth"] >= cfg["T_motif"]],
                          key=lambda g: -(g["train"] + g["synth"]))[: cfg["n_avoid_groups"]]
            avoid_flows = []
            for g in gs:
                for fl, f in g["flows"].items():
                    if f["synth"] >= f.get("T_flow", cfg["T_flow"]):
                        avoid_flows.append((f["synth"], fl))
            avoid_flows = [fl for _, fl in sorted(avoid_flows, reverse=True)[: cfg["n_avoid_flows"]]]
            big = sorted([c for g in full for c in g["clusters"]], key=lambda c: -c["count"])
            avoid_q = [c["examples"][0] for c in big[: cfg["n_avoid_queries"]]]
            cands = []
            for g in gs:
                if g["train"] + g["synth"] < cfg["T_motif"]:
                    cands.append((g["motif"], g["train"] + g["synth"]))
            maxlen = 4 if kind in ("IMG", "IMG2") else 5
            for m, v in self.virtual.items():
                if kind in v["kinds"] and len(m.split("→")) - 1 <= maxlen:
                    cands.append((m, -1))   # -1 marks virtual
            needs = []
            if cands:
                def w(m, c):
                    base = self.boost.get(m, 1.0)
                    if c < 0:   # virtual: shorter patterns are more natural
                        return base * self.cfg.get("virtual_weight", 0.15) / (len(m.split("→")) - 1)
                    return base * 3.0 / math.sqrt(c + 1)
                keys = [-math.log(rng.random() + 1e-12) / w(m, c) for m, c in cands]
                order = sorted(range(len(cands)), key=lambda i: keys[i])
                needs = [cands[i][0] for i in order[: cfg["n_needs"]]]
            return {"avoid_groups": [(g["motif"], g["train"] + g["synth"]) for g in full],
                    "avoid_flows": avoid_flows, "avoid_queries": avoid_q, "needs": needs,
                    "recent": list(self.recent.get(kind, []))}

    # ------------------------------------------------------------------ persistence / stats
    def save(self, path):
        with self.lock:
            embs, out = [], {"cfg": self.cfg, "virtual": self.virtual, "boost": self.boost, "groups": []}
            for g in self.groups.values():
                gg = {k: v for k, v in g.items() if k != "clusters"}
                gg["clusters"] = []
                for c in g["clusters"]:
                    cc = {k: v for k, v in c.items() if k != "centroid"}
                    cc["emb_row"] = len(embs); embs.append(c["centroid"])
                    gg["clusters"].append(cc)
                out["groups"].append(gg)
            with open(path, "w") as f:
                json.dump(out, f, ensure_ascii=False)
            np.save(path.replace(".json", "_emb.npy"), np.asarray(embs, dtype=np.float16))

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        E = np.load(path.replace(".json", "_emb.npy")).astype(np.float32)
        m = cls(d["cfg"])
        m.virtual, m.boost = d["virtual"], d.get("boost", {})
        for gg in d["groups"]:
            for c in gg["clusters"]:
                c["centroid"] = E[c.pop("emb_row")]
            m.groups[gg["motif"]] = gg
        return m

    def stats(self):
        g = self.groups.values()
        return {"groups": len(self.groups), "virtual": len(self.virtual),
                "flows": sum(len(x["flows"]) for x in g), "clusters": sum(len(x["clusters"]) for x in g),
                "train": sum(x["train"] for x in g), "synth": sum(x["synth"] for x in g)}
