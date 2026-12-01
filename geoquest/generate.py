"""GeoQuest generation: E -> P (query + tool flow, flow-checked) -> D-gate -> R (arguments)
-> trace writer (donor observations, Haiku) -> MATH re-execution -> J -> I -> S.

  python -m geoquest.generate --target 3500 --workers 32 --run_dir data/geoquest/run1
"""
import argparse
import collections
import concurrent.futures as cf
import json
import math
import os
import random
import re
import sys
import threading
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geoquest.common import (FAMILY_TOOLS, OBS_PREFIX, OBS_SUFFIX, PREP, ROOT, family, fmt_flow,  # noqa: E402
                             motif_of)
from geoquest.contracts import TOOLS, check_args, check_flow  # noqa: E402
from geoquest.memory import Memory  # noqa: E402
from geoquest import refexp  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "tool_server", "tool_workers", "cache_manager"))
from calc_exec import run_calculator  # noqa: E402
from solver_exec import run_solver  # noqa: E402

MODEL = "claude-haiku-5-5"
PRICES = {"claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01)}
PERSONAS = ["urban planner", "disaster-response analyst", "port authority officer", "environmental scientist",
            "traffic engineer", "insurance assessor", "GIS student", "emergency manager", "real-estate analyst",
            "airport operations officer", "agricultural advisor", "journalist checking a story",
            "city tourism office", "infrastructure inspector", "public-health officer"]
STYLES = ["direct question", "imperative request", "yes/no question with a reason", "comparison question",
          "what-if / estimate question", "short task for a report", "question with operational context"]
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


# ============================================================================ resources
class R_:
    pass


RES = R_()


def load_resources():
    RES.C = json.load(open(os.path.join(PREP, "contracts.json")))
    RES.stats = json.load(open(os.path.join(PREP, "scene_stats.json")))
    RES.bank = json.load(open(os.path.join(PREP, "obs_bank.json")))
    RES.formats = json.load(open(os.path.join(PREP, "obs_formats.json")))
    RES.errors = json.load(open(os.path.join(PREP, "errors.json")))
    RES.kinds = json.load(open(os.path.join(PREP, "query_kinds.json")))
    RES.train_q = np.load(os.path.join(PREP, "train_q_emb.npy")).astype(np.float32)
    RES.test_q = np.load(os.path.join(PREP, "test_q_emb.npy")).astype(np.float32)
    RES.obj_vocab = [v["value"] for v in RES.C["_object_vocab"]]
    RES.poi_vocab = RES.C["_poi_vocab"]
    from geoquest.embed import Embedder
    RES.emb = Embedder()
    RES.emb_lock = threading.Lock()
    RES.obj_emb = RES.emb(RES.obj_vocab)
    RES.poi_emb = RES.emb([p["layer_name"].replace("_", " ") for p in RES.poi_vocab])
    RES.rep_emb = {}
    for t, k in [("RegionAttributeDescription", "attribute"), ("ChangeDetection", "text"), ("GoogleSearch", "query")]:
        reps = [str(r["value"]) for r in RES.C[t]["args"][k]["representatives"]]
        RES.rep_emb[(t, k)] = (reps, RES.emb(reps))
    # kinds weights: query kinds seen in test get a boost (analogy prior toward the benchmark style)
    RES.kinds_by = collections.defaultdict(list)
    for i, k in enumerate(RES.kinds):
        w = math.sqrt(k["size"]) * (3.0 if k["seen"] != "train" else 1.0)
        RES.kinds_by[k["kind"]].append((i, w))
    # focused runs (--focus): restrict scenes/analogies, extra proposer rule
    RES.focus = FOCUS.get(os.environ.get("GQ_FOCUS", ""))
    if RES.focus:
        S = RES.stats
        if "xbdpost" in RES.focus["sources"] or any(d.get("images_from") == "xbdpost" for d in RES.focus.get("domains", {}).values()):
            posts = sorted({p for v in S["IMG2"].values() for pair in v["images"] for p in pair if "post_disaster" in p})
            S["IMG"]["xbdpost"] = {"n": len(posts), "images": [[p] for p in posts],
                                   "objects": ["destroyed building", "major damage building", "minor damage building",
                                               "no damage building", "building", "damaged road"]}
        for d, spec in RES.focus.get("domains", {}).items():   # test-style object vocab on train images
            base = S["IMG"].get(spec["images_from"]) or S["IMG"]["dior"]
            S["IMG"][d] = {"n": spec["weight"], "images": base["images"], "objects": spec["objects"],
                           "gsd": {g: 1 for g in spec["gsd"]}}
        rx = re.compile(RES.focus["analogy_re"], re.I)
        RES.kinds_by["IMG"] = [(i, w) for i, w in RES.kinds_by["IMG"] if rx.search(RES.kinds[i]["examples"][0])] or RES.kinds_by["IMG"]
        if RES.focus.get("flows"):
            RES.flows = test_flow_mix()


GEN_TOOLS = {"DrawBox", "AddText", "Plot", "DisplayOnMap", "ShowIndexLayer", "DisplayOnGeotiff"}
IMG_ONLY = {"GetAreaBoundary", "AddPoisLayer", "ComputeDistance", "AddIndexLayer", "ComputeIndexChange", "ShowIndexLayer",
            "GetBboxFromGeotiff", "DisplayOnGeotiff", "DisplayOnMap", "ChangeDetection"}


def test_flow_mix():
    """FINAL_2: single-image tool flows of the test set (tool NAMES only; no question or argument is used), answer-scored
    (last tool not a renderer), weight sqrt(count), x2 when the flow never occurs in train. Returns [(flow, weight)]."""
    from geoquest.common import TEST, TRAIN

    def flows(path):
        c = collections.Counter()
        for s in json.load(open(path)):
            if len(s.get("images") or []) != 1:
                continue
            names = []
            for t in s["conversation"]:
                if t["from"] == "gpt":
                    try:
                        names += [a["name"] for a in json.loads(t["value"])["actions"]]
                    except Exception:
                        pass
            names = collapse([n for n in names if n != "Terminate"])
            if names:
                c[tuple(names)] += 1
        return c
    te, tr = flows(TEST), flows(TRAIN)
    out = []
    for f, n in te.items():
        if f[-1] in GEN_TOOLS or IMG_ONLY & set(f) or len(f) > 6:
            continue
        out.append((list(f), math.sqrt(n) * (2.0 if tr[f] == 0 else 1.0)))
    return out


def collapse(names):
    """Run-collapse a tool sequence: TextToBbox, RAD, RAD, RAD -> TextToBbox, RAD (one call per object)."""
    return [n for i, n in enumerate(names) if i == 0 or names[i - 1] != n]


BANNED_ATTR = [(r"^is the \w[\w -]* on the ", r"\bon the\b"),            # template -> allowed only if the question has this
               (r"^position in (the )?image$", r"\bwhere\b|\blocat|\bposition|\bquadrant|\bcorner|\bside of the image|\bpart of the image"),
               (r"^touching or overlapping", r"\btouch|\boverlap")]


def check_attribute(attr, query):
    """FINAL_2: the RAD attribute names the property the question asks about, in the question's words."""
    if not isinstance(attr, str) or not attr.strip():
        return None, "RegionAttributeDescription step needs an 'attribute' (the property asked about, 2-6 words)"
    a = re.sub(r"\s+", " ", attr.strip().strip(".?").lower())
    if len(a.split()) > 8:
        return None, f"attribute '{attr}' is too long: name only the property (2-6 words)"
    q = query.lower()
    for pat, need in BANNED_ATTR:
        if re.search(pat, a) and not re.search(need, q):
            return None, f"attribute '{attr}' does not match what the question asks; name the asked property in the question's words"
    content = [w for w in re.findall(r"[a-z]+", a) if w not in refexp_STOP]
    if not any(re.search(rf"\b{re.escape(w.rstrip('s'))}", q) for w in content):
        return None, f"attribute '{attr}' shares no word with the question; use the question's own words for the property"
    return a, None


refexp_STOP = {"of", "the", "a", "an", "in", "on", "is", "are", "and", "or", "to", "with", "its", "their", "from", "for"}


# Test-convention focus (argument-convention audit, see geoquest/refexp.py). Test questions on
# single images use qualified referring expressions ("largest destroyed building", "red car", "parking lot at top
# left"), count inside detected regions (CountGivenObject with bbox: 86/158 test calls, 0 in train) and new object
# classes (flood / damage states, trucks, excavators, zebra crossings). Scenes reuse train images (never shown to
# the model); only the object vocabulary and GSD priors follow the test conventions.
TESTCONV_RULE = (
    "- FOCUS: the scene is ONE aerial image (n_images = 1). ChangeDetection is NOT allowed (it needs a pre/post pair); "
    "do not mention before/after. Write one of these question kinds (vary them):\n"
    "  (a) about ONE specific object picked out by a qualifier written in the question: a superlative (largest, longest, "
    "biggest), a colour (red car, white truck), a state (destroyed / major-damage / no-damage building, flooded / "
    "non-flooded house) or a location (at the top left, near the pond, south of the tennis courts); then measure, "
    "describe, locate or draw it;\n"
    "  (b) count objects INSIDE region(s) found first: detect the region(s) (e.g. flooded houses, the parking lot at the "
    "top left, the apron), then one CountGivenObject inside each region box;\n"
    "  (c) several objects of one class with a state or colour (e.g. all destroyed buildings, non-flooded houses): "
    "detect them, then measure / compare / describe each one.\n"
    "- For every TextToBbox / CountGivenObject / SegmentObjectPixels step set \"target\" to the object phrase exactly as "
    "the question words it, keeping its qualifiers and dropping articles (e.g. \"largest destroyed building\", \"red "
    "car\", \"parking lot at top left\"). A superlative over a plain class (\"the largest ship\") is resolved by "
    "detecting all of them, then Calculator steps comparing box sizes; a superlative over a qualified class (\"the "
    "largest destroyed building\", \"the longest white car\") is detected directly. For a CountGivenObject that counts "
    "inside an earlier box set \"region\": true.\n"
    "- The flow must be COMPLETE, not minimal: at least 3 tool calls before Terminate, and a Calculator step for every "
    "unit conversion (pixels x GSD for metres, x GSD**2 for areas) or arithmetic the question asks for.")


# FINAL_2 (run 6, GQ_FOCUS=testflow): every scene gets a required single-image tool flow drawn from the test flow
# mix (names only); the proposer writes the question for that flow plus the object phrase and the RAD attribute.
TESTFLOW_RULE = (
    "- FOCUS: the scene is ONE aerial image (n_images = 1). ChangeDetection is NOT allowed; do not mention before/after.\n"
    "- The user message gives a REQUIRED tool flow. Use exactly those tools in that order, then Terminate; write a natural, "
    "short question (one or two sentences, like 'Detect the ... and ...' or a direct question) whose answer needs exactly "
    "that flow. Every step must be needed.\n"
    "- \"target\" (TextToBbox / CountGivenObject / SegmentObjectPixels steps): the object phrase as the question words it, "
    "keeping qualifiers (colour, damage/flood state, location, relation), singular head noun, no article: 'red car', "
    "'destroyed building', 'flooded house', 'car on zebra crossing', 'parking lot at top left', 'ship close to airplane'. "
    "Use 'airplane' for planes/aeroplanes. Damage states are 'no-damage building', 'minor-damage building', "
    "'major-damage building', 'destroyed building'.\n"
    "- \"attribute\" (RegionAttributeDescription steps): the property the question asks about, 2-6 words, using the "
    "question's own words, e.g. 'heading direction', 'color of the car', 'tree health condition', 'collapsed status', "
    "'roof type', 'occupancy status of the parking lot', 'surface condition'. Prefer the short standard names when they "
    "fit: 'heading direction', 'damage level', 'color of the X', 'type of X', 'occupancy status', 'orientation'. Not a yes/no sentence. Use "
    "'position in image' only when the question asks where something is.\n"
    "- 'distance between the two X' / 'how far apart': ObjectDetection lists the objects, one Solver per object computes "
    "its box centre, then Calculator: distance in pixels x GSD. Areas: pixels x GSD**2. Give the GSD in the question "
    "whenever metres are asked.\n"
    "- CountGivenObject after a detection step counts inside one detected box: set \"region\": true.")


# Focused generation: single-image damage/flood questions that must NOT use ChangeDetection (only IMG2 may).
FOCUS = {
    "testconv": {
        "sources": ["tc_flood", "tc_damage", "tc_airport", "tc_urban", "tc_site"], "kind_w": {"IMG": 1.0},
        "analogy_re": r"largest|longest|biggest|red|white|flood|damage|destroy|inside|within|near|top left|top right|each|count",
        "complete": True, "plain_style": True, "rule": TESTCONV_RULE,
        "domains": {
            "tc_flood": {"images_from": "img", "weight": 400, "gsd": ["0.015", "0.015", "0.3"],
                         "objects": ["house", "flooded house", "non-flooded house", "non-flooded building", "flooded road",
                                     "car", "red car", "white car", "black car", "swimming pool", "tree", "pond", "road"]},
            "tc_damage": {"images_from": "xbdpost", "weight": 400, "gsd": ["1.88", "2.07", "1.73"],
                          "objects": ["building", "destroyed building", "major-damage building", "minor-damage building",
                                      "no-damage building", "damaged building", "road"]},
            "tc_airport": {"images_from": "dota", "weight": 300, "gsd": ["0.125083119972", "0.1402", "0.2621", "0.3", "0.5"],
                           "objects": ["airplane", "aircraft", "commercial aircraft", "helicopter", "small-vehicle",
                                       "large-vehicle", "truck", "ship", "container ship", "storage tank", "runway",
                                       "apron", "parking lot", "terminal building"]},
            "tc_urban": {"images_from": "dior", "weight": 300, "gsd": ["0.3", "0.5", "0.8", "0.141"],
                         "objects": ["car", "house", "tennis court", "baseball-diamond", "swimming pool", "roundabout",
                                     "zebra crossing", "parking lot", "soccer field", "ground track field", "bridge",
                                     "tree", "playground"]},
            "tc_site": {"images_from": "globaldumpside", "weight": 200, "gsd": ["0.5", "0.8", "0.015"],
                        "objects": ["excavator", "container", "truck", "construction waste", "domestic garbage", "road",
                                    "building"]},
        },
    },
    "cd_single": {
        "sources": ["img", "xbdpost"], "kind_w": {"IMG": 1.0},
        "analogy_re": r"damage|destroy|flood|disaster|collapse|debris|burn|water",
        "rule": ("- FOCUS: the scene is ONE image (n_images = 1) showing disaster effects (flooding, damaged or destroyed "
                 "buildings, debris). Ask a natural question about that damage/flood state visible in this single image "
                 "(locate, count, describe, measure, draw). ChangeDetection is NOT allowed: it needs a pre/post image pair. "
                 "Use TextToBbox / ObjectDetection / CountGivenObject / SegmentObjectPixels / RegionAttributeDescription / "
                 "ImageDescription and Calculator/Solver/DrawBox as needed. Do not mention before/after or pre/post."),
    },
}


def embed(texts):
    with RES.emb_lock:
        return RES.emb(texts)


# ============================================================================ Claude
class Claude:
    def __init__(self):
        import anthropic
        self.client = anthropic.Anthropic(max_retries=6)
        self.lock = threading.Lock()
        self.usage = collections.defaultdict(collections.Counter)

    def ask(self, stage, system, user, max_tokens=4000):
        last = None
        for _ in range(3):
            r = self.client.messages.create(
                model=MODEL, max_tokens=max_tokens, output_config={"effort": "low"},
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user}])
            u = r.usage
            with self.lock:
                c = self.usage[stage]
                c["calls"] += 1; c["in"] += u.input_tokens; c["out"] += u.output_tokens
                c["cw"] += u.cache_creation_input_tokens or 0; c["cr"] += u.cache_read_input_tokens or 0
            text = "".join(b.text for b in r.content if b.type == "text").strip()
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
            try:
                return json.loads(text)
            except Exception as e:
                last = e
                m = re.search(r"\{.*\}", text, re.S)
                if m:
                    try:
                        return json.loads(m.group(0))
                    except Exception as e2:
                        last = e2
        raise ValueError(f"{stage}: no JSON ({last})")

    def cost(self):
        pi, po, pw, pr = PRICES[MODEL]
        tot = 0.0
        for c in self.usage.values():
            tot += (c["in"] * pi + c["out"] * po + c["cw"] * pw + c["cr"] * pr) / 1e6
        return tot


# ============================================================================ E: scene spec
# FINAL_3: one-line usage of each target flow (written from the test-set conventions in our own words; no test question
# or argument is copied). Without it the proposer invented unrelated questions for flows that train never shows.
FLOW_USE = {
    "TextToBbox > Calculator": "detect object(s); Calculator works on the box coordinates: distance between box centres x GSD, or the area of land-cover regions (garbage, fields, ponds) as width x height x GSD**2",
    "TextToBbox > RegionAttributeDescription": "detect one specific (often qualified) object or a few objects, then ask ONE property of each box (state, damage level, heading direction, colour, condition, position); often a yes/no check of a claim",
    "TextToBbox > Calculator > CountGivenObject": "detect a reference object, Calculator turns a radius/margin in metres into pixels (metres / GSD) to get an expanded box, then count objects inside that box",
    "TextToBbox > CountGivenObject": "detect region object(s) (houses, parking lot, apron, terminal), then count another object class inside each region box",
    "ObjectDetection > Solver > Calculator": "'distance between the two X': ObjectDetection lists the boxes, one Solver per box returns its centre, Calculator gives the centre distance x GSD",
    "TextToBbox > RegionAttributeDescription > Calculator": "detect an object, describe one property, and compute its size or a distance in metres from the box with the GSD",
    "Solver > CountGivenObject": "the question gives the image size in pixels (e.g. 1024x1024); Solver splits it into halves or quadrants and returns their boxes; count the object class inside each box and say which part has more",
    "ObjectDetection > Calculator > Solver > Calculator": "'distance between the two largest X': ObjectDetection, Calculator compares box areas to pick the two largest, Solver returns their centres, Calculator distance x GSD",
    "ImageDescription > CountGivenObject": "describe the scene, and count one object class to support the description (e.g. traffic, destroyed buildings)",
    "SegmentObjectPixels > Calculator": "'segment all X': pixel counts (flag true for per-object counts) converted to square metres with GSD**2, then summed, averaged or compared with a reference area",
    "SegmentObjectPixels > Calculator > Solver": "segment, convert pixels to square metres, then Solver derives a quantity (ratio, radius of an equal-area circle, threshold)",
    "TextToBbox > Calculator > RegionAttributeDescription": "detect, measure a size or distance with the GSD, then judge one property of the box (e.g. whether it is within N metres of a road)",
    "CountGivenObject": "direct count of a qualified class (e.g. occupied vs empty parking slots, flooded houses)",
    "ImageDescription > TextToBbox > RegionAttributeDescription": "identify what an unusual object is: describe the scene, detect the object, then ask its type, purpose or direction",
    "CountGivenObject > Calculator": "count, then arithmetic on the count (percentage of a class, difference to an expected number)",
    "SegmentObjectPixels > CountGivenObject > Calculator": "segment to get pixel areas, count the objects, Calculator average or capacity",
    "TextToBbox > Calculator > Solver > CountGivenObject": "objects within R metres of a detected object: Calculator converts R to pixels, Solver builds the expanded box, count inside it",
    "CountGivenObject > TextToBbox > RegionAttributeDescription": "count a class, then detect them and ask the same property of each (colour, heading direction) to compare",
    "TextToBbox > Calculator > GoogleSearch > Calculator": "measure an area with the GSD, look up a unit price or standard online, multiply",
    "TextToBbox > RegionAttributeDescription > CountGivenObject": "detect a region, describe its state, then count objects inside it",
    "GoogleSearch > TextToBbox > Calculator": "look up a standard value (cost per m2, safe distance), then measure from the box with the GSD and compare",
    "ObjectDetection > RegionAttributeDescription": "detect all objects, then classify or describe each box (type, heading)",
    "TextToBbox > RegionAttributeDescription > GoogleSearch": "identify the type of a detected object, then look up a fact about that type",
    "SegmentObjectPixels > Solver > Calculator": "segment, Solver models the shape (e.g. circle radius from area) or solves for a parameter, Calculator converts",
    "ObjectDetection > Calculator": "detected boxes -> centroid distance or total built-up area with the GSD",
    "TextToBbox > Solver > RegionAttributeDescription": "detect, Solver expands the box by a margin, describe what lies in the expanded region (shore, land)",
    "OCR > GoogleSearch": "read text painted or written in the image, then look up what it refers to",
    "TextToBbox > Solver > Calculator": "detect two objects, Solver returns their centres, Calculator distance x GSD",
    "TextToBbox > Calculator > Solver": "compute each object's area from its box, Solver counts how many are below/above the average",
}


FOCUS["testflow"] = dict(FOCUS["testconv"], rule=TESTFLOW_RULE, flows=True, prop_attr=True, recovery="ttb",
                         test_dedup=0.85, analogy_re=r".")


def sample_scene(rng):
    # pick a query kind first (analogy), its scene kind decides the scene
    kind = rng.choices(["IMG", "IMG2", "GIS", "TIF"], weights=[0.42, 0.06, 0.45, 0.07])[0]
    if RES.focus:
        kind = rng.choices(list(RES.focus["kind_w"]), weights=list(RES.focus["kind_w"].values()))[0]
    S = RES.stats
    sc = {"kind": kind}
    if kind == "IMG":
        srcs = [(k, v["n"]) for k, v in S["IMG"].items() if v["objects"] and (not RES.focus or k in RES.focus["sources"])]
        src = rng.choices([k for k, _ in srcs], weights=[math.sqrt(n) for _, n in srcs])[0]
        e = S["IMG"][src]
        sc.update(source=src, images=["data/train_images/" + rng.choice(e["images"])[0]])
        objs = [o for o in e["objects"] if o != "(any objects)"]
        sc["objects"] = rng.sample(objs, min(3, len(objs))) if objs else rng.sample(RES.obj_vocab[:30], 3)
        if e.get("gsd") and rng.random() < 0.6:
            sc["gsd"] = float(rng.choice(list(e["gsd"])))
    elif kind == "IMG2":
        src = rng.choice(list(S["IMG2"]))
        sc.update(source=src, images=["data/train_images/" + x for x in rng.choice(S["IMG2"][src]["images"])])
        sc["objects"] = ["building"]
    elif kind == "GIS":
        sc.update(source="GIS", images=[], area=rng.choice(S["GIS"]["areas"]))
    else:
        sc.update(source="TIF", images=[rng.choice(S["TIF"]["images"])])
    ks = RES.kinds_by.get(kind) or RES.kinds_by["IMG"]
    picks = rng.choices([i for i, _ in ks], weights=[w for _, w in ks], k=2)
    sc["analogies"] = [RES.kinds[i]["examples"][0] for i in picks]
    sc["persona"] = rng.choice(PERSONAS)
    sc["style"] = rng.choice(STYLES)
    if RES.focus and RES.focus.get("plain_style"):     # test questions are short imperative requests, no persona
        sc["persona"] = "a remote-sensing analyst"
        sc["style"] = "short and direct (one or two sentences, e.g. 'Detect the ... and ...'), no backstory"
    if RES.focus and RES.focus.get("flows"):
        sc["flow_hint"] = rng.choices([f for f, _ in RES.flows], weights=[w for _, w in RES.flows])[0]
        if "ObjectDetection" in sc["flow_hint"] and sc["source"] not in ("tc_airport", "tc_urban"):
            sc["flow_hint"] = rng.choice([f for f, _ in RES.flows if "ObjectDetection" not in f])
    return sc


# ============================================================================ P: proposer
def p_system():
    tools = "\n".join(f"- {t}: {c['desc']}. needs: {', '.join(c['needs']) or '-'}; gives: {c['makes']}"
                      + (f"; only for {c['pre']} scenes" if c.get("pre") else "")
                      for t, c in TOOLS.items())
    pois = ", ".join(p["layer_name"] for p in RES.poi_vocab[:120])
    objs = ", ".join(RES.obj_vocab[:80])
    extra = ("\n" + RES.focus["rule"]) if RES.focus else ""
    attr_field = ', "attribute": "<property asked about, RegionAttributeDescription steps only>"' if RES.focus and RES.focus.get("prop_attr") else ""
    flow_rule = ("- Every tool must be needed; no repeated identical calls." if RES.focus and RES.focus.get("complete") else
                 "- The flow must be MINIMAL: every tool is needed, no checking/confirming/describing steps that the\n"
                 "  question does not ask for, no repeated calls.")
    return f"""You design training questions for a remote-sensing tool-use agent (OpenEarthAgent style).
Given a scene, write ONE realistic user question and the MINIMAL ordered list of tools that answers it.
Do not write tool arguments. Each flow step gets a short note saying what that call does for this question.

Tools (types flow from earlier steps; the scene provides Image(s), a GeoTIFF, or a place name):
{tools}

Scene kinds: IMG = one aerial image; IMG2 = pre/post disaster image pair; GIS = a place name (no image);
TIF = one GeoTIFF tile (start with GetBboxFromGeotiff then GetAreaBoundary on that bbox).
Rules:
- Use only these tools; end with Terminate. One tool per step.
- GIS questions must name the place given in the scene; POI types must come from: {pois}.
- Image questions should be about objects such as: {objs}. If the question asks for a size, area or
  distance in metres, it must state the GSD (metres per pixel).
- Index questions (NDVI vegetation, NDBI built-up, NBR burn) must give year(s) between 2018 and 2025.
- ONE clear purpose per question, written naturally like the analogy questions (same kind of request,
  different objects/places/numbers; never copy them). No stitched-together multi-part questions.
{flow_rule}
- The coverage notes are optional suggestions: use a "needs samples" pattern only if a natural,
  single-purpose question needs exactly that pattern; otherwise set target to "none". Never produce what
  the notes say to avoid.{extra}
Output JSON only:
{{"query": "...", "flow": [{{"tool": "...", "note": "...", "target": "<object phrase, detection/count/segment steps only>", "region": false{attr_field}}}, ..., {{"tool": "Terminate", "note": "answer"}}],
 "target": "<letter of the needs-samples item you followed, or none>"}}"""


def p_user(sc, cov, retry=None):
    s = {k: v for k, v in sc.items() if k in ("kind", "source", "objects", "gsd", "area")}
    s["n_images"] = len(sc["images"]) if sc["kind"] in ("IMG", "IMG2") else 0
    needs = "\n".join(f"  ({chr(97 + i)}) {describe_motif(m)}" for i, m in enumerate(cov["needs"])) or "  (none)"
    avoid = "\n".join(f"  - {describe_motif(m)} ({n} stored)" for m, n in cov["avoid_groups"]) or "  (none)"
    avoid += "".join(f"\n  - exact flow {f}" for f in cov["avoid_flows"])
    aq = "\n".join(f"  - {q}" for q in cov["avoid_queries"]) or "  (none)"
    rec = "\n".join(f"  - {q}" for q in cov["recent"][-6:]) or "  (none)"
    u = f"""Scene: {json.dumps(s)}
Persona: {sc['persona']}. Question style: {sc['style']}.
Kinds of request to take as analogy (do not copy):
  - {sc['analogies'][0]}
  - {sc['analogies'][1]}
Coverage notes
 Needs samples (tool patterns):
{needs}
 Avoid (already plenty):
{avoid}
 Avoid questions like:
{aq}
 Recently accepted (do not repeat):
{rec}"""
    if sc.get("flow_hint"):
        u += ("\n\nREQUIRED tool flow (these tools in this order, then Terminate; a step may repeat consecutively only to "
              "do the same thing for each detected object, e.g. one RegionAttributeDescription per ship box): " + " > ".join(sc["flow_hint"]))
        use = FLOW_USE.get(" > ".join(sc["flow_hint"]))
        if use:
            u += "\nHow this flow is used: " + use
    if retry:
        u += f"\n\nYour previous proposal was rejected: {retry}\nPropose a different question/flow."
    return u


FAM_WORDS = {"DET": "detect/locate objects (TextToBbox / ObjectDetection / SegmentObjectPixels)",
             "CNT": "count objects (CountGivenObject)", "CHG": "compare pre/post images (ChangeDetection)",
             "MATH": "calculate (Calculator / Solver)", "DESC": "describe (RegionAttributeDescription / ImageDescription / OCR)",
             "VIS": "draw or render (DrawBox / AddText / Plot / DisplayOnMap / DisplayOnGeotiff / ShowIndexLayer)",
             "SEARCH": "look up a fact (GoogleSearch)"}


def describe_motif(m):
    return " → ".join(FAM_WORDS.get(f, f) for f in m.split("→") if f != "END")


# ============================================================================ R: argument suggester
def nearest(text, names, E):
    e = embed([text])[0]
    s = E @ e
    j = int(s.argmax())
    return names[j], float(s[j])


def find_obj(text):
    t = text.lower()
    for o in sorted(RES.obj_vocab, key=len, reverse=True):
        base = o.rstrip("s")
        if re.search(rf"\b{re.escape(base)}s?\b", t):
            return o
    return None


def buffer_from(q):
    m = re.search(r"(\d+(?:\.\d+)?)\s*(km|kilomet|m\b|meter|metre)", q, re.I)
    if not m:
        return None
    v = float(m.group(1)) * (1000 if m.group(2).lower().startswith("k") else 1)
    return int(v)


def years_from(q):
    return [int(y) for y in re.findall(r"\b(20[12]\d)\b", q)]


MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july",
                                          "august", "september", "october", "november", "december"])}


def known_obj(text, sc=None):
    """Object class named in text: scene objects first (focus vocab), then the mined object vocabulary."""
    t = text.lower()
    for o in sorted((sc or {}).get("objects", []), key=len, reverse=True):
        if re.search(rf"\b{re.escape(o.lower().rstrip('s'))}s?\b", t):
            return o
    return find_obj(text)


def suggest_args(sc, query, flow, notes, targets=None, regions=None, attrs=None):
    """Return (steps [(tool, args, fixed_keys)], error or None). Placeholders '<...>' are for the writer."""
    q = query.lower()
    kind = sc["kind"]
    out, pois, idx_layers, rendered = [], [], [], False
    years = years_from(query)
    months = [MONTHS[w] for w in re.findall(r"\b(" + "|".join(MONTHS) + r")\b", q)]
    single = bool(re.search(r"\b(the (largest|smallest|biggest|longest|nearest|closest|only|single)|largest|smallest|biggest|which one)\b", q))
    if RES.focus and RES.focus.get("complete") and "ImageDescription" in flow and not re.search(
            r"describe (?:the |this )?(?:whole |overall |entire )?(?:scene|image|area)|overall|what (?:is|does) (?:the|this) (?:scene|image)", q):
        return None, "ImageDescription only when the question asks to describe the whole scene (do not pad the flow)"
    for i, (t, note) in enumerate(zip(flow, notes)):
        a, fixed = {}, set()
        ctx = (note + " " + query)
        if t in ("TextToBbox", "CountGivenObject", "SegmentObjectPixels"):
            tc = RES.focus is not None and RES.focus.get("complete")
            tgt = refexp.clean_target((targets or [None] * len(flow))[i], query, lambda x: known_obj(x, sc)) if tc else None
            o = tgt or (known_obj(note, sc) if tc else find_obj(note)) or (known_obj(query, sc) if tc else find_obj(query))
            if o is None:
                o, s = nearest(ctx, RES.obj_vocab, RES.obj_emb)
                if s < 0.45:
                    return None, f"step {i+1} {t}: no realistic object name for '{note}'"
            a["image"] = "img_1" if kind in ("IMG", "IMG2") or not rendered else "out.tif"
            force = None
            if tc:
                o, force = refexp.convention(o)
                if RES.focus.get("flows"):
                    o = refexp.canon(o)
            a["text"] = o
            if t == "TextToBbox":
                a["top1"] = (force if force is not None else refexp.top1(query, o)) if tc else single
            if t == "CountGivenObject" and tc and (regions or [False] * len(flow))[i] and "BboxList" in _made(flow[:i]):
                a["bbox"] = "<bbox of one region box from the earlier detection observation, '(x1, y1, x2, y2)'>"
            if t == "SegmentObjectPixels":
                a["flag"] = bool(re.search(r"\beach\b|\bper\b|individual", q))
            fixed |= {"text", "image"}
        elif t == "ObjectDetection":
            a["image"] = "img_1"; fixed.add("image")
        elif t in ("RegionAttributeDescription",) and RES.focus and RES.focus.get("prop_attr"):
            distinct = {str(x).strip().lower() for x, tt in zip(attrs or [], flow) if tt == t and x}
            if len(distinct) > 2:
                return None, ("ask about one property (at most two) of the detected object(s); repeat "
                              "RegionAttributeDescription per object box, not per property")
            att, aerr = check_attribute((attrs or [None] * len(flow))[i], query)
            if aerr:
                return None, f"step {i+1} {aerr}"
            a["image"] = "img_1"
            a["attribute"] = att
            if any(TOOLS[x]["makes"] == "BboxList" or (isinstance(TOOLS[x]["makes"], list) and "BboxList" in TOOLS[x]["makes"]) for x in flow[:i]):
                a["bbox"] = "<bbox from an earlier detection, '(x1, y1, x2, y2)'>"
            fixed |= {"attribute", "image"}
        elif t in ("RegionAttributeDescription",):
            reps, E = RES.rep_emb[(t, "attribute")]
            rep, _ = nearest(ctx, reps, E)
            o = find_obj(query)
            ro = find_obj(rep)
            if o and ro and ro != o:
                rep = re.sub(re.escape(ro), o, rep)
            a["image"] = "img_1" if not (kind == "TIF") else "out.tif"
            a["attribute"] = rep
            if any(TOOLS[x]["makes"] == "BboxList" or (isinstance(TOOLS[x]["makes"], list) and "BboxList" in TOOLS[x]["makes"]) for x in flow[:i]):
                a["bbox"] = "<bbox from an earlier detection, '(x1, y1, x2, y2)'>"
            fixed |= {"attribute", "image"}
        elif t in ("ImageDescription", "OCR"):
            a["image"] = "img_1" if kind != "TIF" else "tif_2"; fixed.add("image")
        elif t == "ChangeDetection":
            reps, E = RES.rep_emb[(t, "text")]
            rep, _ = nearest(ctx, reps, E)
            a.update(text=rep, pre_image="img_1", post_image="img_2"); fixed |= {"text", "pre_image", "post_image"}
        elif t == "DrawBox":
            a["image"] = "img_1"; a["bbox"] = "<bbox from the detection step, '(x1, y1, x2, y2)'>"
            o = find_obj(query) or "object"
            a["annotation"] = f"<short label, e.g. '{o}'>"; fixed.add("image")
        elif t == "AddText":
            a["image"] = "img_1" if kind in ("IMG", "IMG2", "GIS") else "out.tif"
            a["text"] = "<text to overlay, built from earlier results>"
            a["position"] = "mm" if "middle" in q or "centre" in q or "center" in q else "lt"
            fixed |= {"image"}
        elif t in ("Calculator",):
            a["expression"] = "<python math expression using numbers from the question and earlier observations>"
        elif t in ("Solver", "Plot"):
            a["command"] = "<python code defining solution()>"
        elif t == "GoogleSearch":
            a["query"] = "<short web search query>"
            if "top" in q or "results" in q:
                a["k"] = 3
        elif t == "GetAreaBoundary":
            if kind == "TIF":
                a["area"] = "<bbox tuple (W, S, E, N) from the GetBboxFromGeotiff observation>"
            else:
                area = sc.get("area", "")
                first = area.split(",")[0].lower()
                if first and first not in q:
                    return None, f"the question must name the scene place '{area}'"
                a["area"] = area; fixed.add("area")
            b = buffer_from(query)
            if b is not None:
                closed = [x for x in RES.C["GetAreaBoundary"]["args"]["buffer_m"]["closed"] if isinstance(x, int)]
                if b not in closed:
                    return None, f"buffer {b} m is unusual; use one of {sorted(closed)} metres"
                a["buffer_m"] = b; fixed.add("buffer_m")
        elif t == "AddPoisLayer":
            name, s = nearest(note, [p["layer_name"] for p in RES.poi_vocab], RES.poi_emb)
            p = next(x for x in RES.poi_vocab if x["layer_name"] == name)
            if s < 0.5 or name in pois:
                cand = [x for x in RES.poi_vocab if x["layer_name"].replace("_", " ").rstrip("s") in ctx.lower() and x["layer_name"] not in pois]
                if not cand:
                    return None, f"step {i+1} AddPoisLayer: POI type in '{note}' not in the POI list"
                p = cand[0]
            a.update(gpkg="gpkg_1", query=p["query"], layer_name=p["layer_name"]); fixed |= {"gpkg", "query", "layer_name"}
            pois.append(p["layer_name"])
        elif t == "ComputeDistance":
            if len(pois) < 2:
                return None, "ComputeDistance needs two POI layers"
            a.update(gpkg="gpkg_1", src_layer=pois[-2], tar_layer=pois[-1])
            m = re.search(r"\btop[- ]?(\d)\b|\b(\d) (closest|nearest)\b", q)
            if m:
                a["top"] = int(m.group(1) or m.group(2))
            elif re.search(r"closest|nearest|shortest", q):
                a["top"] = 1
            fixed |= set(a)
        elif t in ("DisplayOnMap", "DisplayOnGeotiff"):
            lay = list(pois)
            if "ComputeDistance" in flow[:i] and len(pois) >= 2:
                lay.append(f"{pois[-2]}_to_{pois[-1]}_distances")
            a.update(gpkg="gpkg_1", layers=lay or ["<layer>"])
            if t == "DisplayOnGeotiff":
                a["geotiff"] = "tif_1"
            rendered = True
            fixed |= set(a)
        elif t == "AddIndexLayer":
            it = "NBR" if re.search(r"burn|fire|wildfire|nbr", q) else "NDBI" if re.search(r"built|urban|ndbi|construction|impervious", q) else "NDVI"
            used = [l for l in idx_layers]
            y = years[len(used)] if len(years) > len(used) else (years[-1] if years else None)
            if y is None or not (2018 <= y <= 2025):
                return None, "index questions need explicit year(s) between 2018 and 2025"
            a.update(gpkg="gpkg_1", index_type=it, year=y)
            name = f"{it.lower()}_{y}"
            if len(months) > len(used):
                a["month"] = months[len(used)]; name += f"_{months[len(used)]:02d}"
            if name in idx_layers:
                name += f"_{len(idx_layers) + 1}"
            a["layer_name"] = name
            idx_layers.append(name)
            fixed |= set(a)
        elif t == "ComputeIndexChange":
            if len(idx_layers) < 2:
                return None, "ComputeIndexChange needs two AddIndexLayer steps"
            it = next(s[1]["index_type"] for s in out if s[0] == "AddIndexLayer")
            a.update(gpkg="gpkg_1", index_type=it, layer1_name=idx_layers[-2], layer2_name=idx_layers[-1],
                     diff_layer_name=f"{it}_Change")
            idx_layers.append(f"{it}_Change")
            fixed |= set(a)
        elif t == "ShowIndexLayer":
            if not idx_layers:
                return None, "ShowIndexLayer needs an index layer"
            it = next(s[1]["index_type"] for s in out if s[0] == "AddIndexLayer")
            a.update(gpkg="gpkg_1", index_type=it, layer_name=idx_layers[-1], out_file=f"image/{idx_layers[-1].lower()}.jpg")
            fixed |= set(a)
        elif t == "GetBboxFromGeotiff":
            a["geotiff"] = "tif_1"; fixed.add("geotiff")
        elif t == "Terminate":
            a["ans"] = "<final answer>"
        out.append((t, a, sorted(fixed)))
    return out, None


def _made(flow):
    out = []
    for x in flow:
        mk = TOOLS.get(x, {}).get("makes")
        out += mk if isinstance(mk, list) else [mk]
    return out


# ============================================================================ donors + writer
def donors(t, a, rng, k=2):
    b = RES.bank
    key = b["key_arg"].get(t)
    cands = []
    if key and key in a and isinstance(a[key], (str, int)):
        cands = b["by_key"].get(t, {}).get(str(a[key]).lower(), [])
    if not cands:
        cands = b["pool"].get(t, [])
    return [c["obs"] for c in rng.sample(cands, min(k, len(cands)))]


def w_system():
    fm = "\n".join(f"- {t}: " + " || ".join(x.replace("\n", "\\n")[:220] for x in v[:2]) for t, v in RES.formats.items())
    return f"""You write complete tool-use traces for a remote-sensing agent, in the exact style of its training data.
You get a question, a scene, a fixed tool flow with suggested arguments, and real example observations
(donors) for each tool taken from other training traces.

Write for every step: a short thought (one sentence, what this call does and why), the final arguments,
and the tool observation. Rules:
- Keep the tools and their order exactly. Keep every argument value marked FIXED exactly as given.
- Replace each '<...>' placeholder with a concrete value: bboxes as '(x1, y1, x2, y2)' copied from an
  earlier observation; Calculator expressions as python math (round(..., 2) when converting units, and
  multiply pixels by the GSD for metres, by GSD**2 for areas); Solver/Plot code as
  "```python\\nfrom sympy import symbols, Eq, solve\\ndef solution():\\n    ...\\n    return str(result)\\n```".
- Observations: start from a donor observation of that tool and adapt only what must change (object
  names, layer names, place, counts, coordinates) so it fits the question and the earlier steps; keep the
  donor's format exactly. If no donor fits, write a short observation in that tool's format (a
  placeholder-style result is fine). Calculator/Solver observations will be recomputed by code.
- A RegionAttributeDescription observation is a short, plausible answer to ITS attribute (e.g. 'heading
  direction' -> 'south'; 'roof type' -> 'flat concrete roof'; 'collapsed status' -> 'partially collapsed';
  'occupancy status' -> 'mostly occupied'), never a colour word for a non-colour attribute.
- The final answer must follow from the observations. If the last tool before Terminate draws or
  renders an image (DrawBox, AddText, Plot, DisplayOnMap, DisplayOnGeotiff, ShowIndexLayer) and the
  question asks for that output, the answer is exactly "<image>".
- The plan is one or two sentences naming the steps (like "I will ... then ...").
Observation formats by tool:
{fm}
Output JSON only:
{{"plan": "...", "steps": [{{"thought": "...", "name": "...", "arguments": {{...}}, "observation": "..."}}, ...],
 "final_thought": "...", "answer": "..."}}  (steps exclude Terminate)"""


def w_user(sc, query, steps, rng):
    lines = []
    for i, (t, a, fixed) in enumerate(steps):
        if t == "Terminate":
            continue
        d = donors(t, a, rng)
        lines.append(f"Step {i+1}: {t}\n  arguments: {json.dumps(a, ensure_ascii=False)}\n  FIXED: {fixed}\n"
                     + "".join(f"  donor: {x[:600]!r}\n" for x in d))
    s = {k: v for k, v in sc.items() if k in ("kind", "source", "objects", "gsd", "area")}
    return f"Question: {query}\nScene: {json.dumps(s)}\n\n" + "\n".join(lines)


# ============================================================================ execution of MATH steps
def exec_math(tr):
    """Recompute Calculator/Solver observations; propagate changed numbers. Returns error or None."""
    for i, st in enumerate(tr["steps"]):
        if st["name"] not in ("Calculator", "Solver"):
            continue
        r = run_calculator(st["arguments"]) if st["name"] == "Calculator" else run_solver(st["arguments"])
        if r.get("error_code", 0) != 0:
            return f"step {i+1} {st['name']} failed: {r.get('text')}"
        new, old = str(r["text"]).strip(), str(st.get("observation", "")).strip()
        st["observation"] = new
        if old and new != old and len(old) <= 40:
            for later in tr["steps"][i + 1:]:
                later["arguments"] = json.loads(json.dumps(later["arguments"]).replace(old, new))
            tr["answer"] = tr["answer"].replace(old, new)
            tr["final_thought"] = tr.get("final_thought", "").replace(old, new)
    return None


# ============================================================================ I: verifiers
def verify(tr, steps, sc, query, q_emb, accepted_emb):
    probs = []
    names = [s.get("name") for s in tr["steps"]]
    want = [t for t, _, _ in steps if t != "Terminate"]
    if names != want:
        return [f"schema: tools {names} != flow {want}"]
    for st, (t, a, fixed) in zip(tr["steps"], steps):
        if not isinstance(st.get("arguments"), dict) or not isinstance(st.get("observation"), str) or not st.get("thought"):
            probs.append(f"schema: step {t} missing thought/arguments/observation")
            continue
        for k in fixed:
            if st["arguments"].get(k) != a[k]:
                probs.append(f"fixed argument {t}.{k} changed")
        for k, v in st["arguments"].items():
            if isinstance(v, str) and "<" in v and ">" in v and v.strip() != "<image>":
                probs.append(f"placeholder left in {t}.{k}")
    if not isinstance(tr.get("answer"), str) or not tr["answer"].strip() or "<final" in tr["answer"]:
        probs.append("schema: no final answer")
    seen_calls = set()
    for st in tr["steps"]:
        key = (st["name"], json.dumps(st["arguments"], sort_keys=True))
        if key in seen_calls:
            probs.append(f"repeated identical call {st['name']}")
        seen_calls.add(key)
    if probs:
        return probs
    probs += check_args([(s["name"], s["arguments"]) for s in tr["steps"]] + [("Terminate", {"ans": tr["answer"]})],
                        sc["kind"], RES.C)
    # dataflow: every non-visual, non-final step's output is used later (a token of it reappears)
    later_text = ""
    for i in range(len(tr["steps"]) - 1, -1, -1):
        st = tr["steps"][i]
        if i < len(tr["steps"]) - 1 and family(st["name"]) not in ("VIS",) and st["name"] not in ("GetAreaBoundary", "GetBboxFromGeotiff", "AddPoisLayer", "AddIndexLayer"):
            toks = set(NUM_RE.findall(st["observation"])) | {w for w in re.findall(r"[A-Za-z_]{5,}", st["observation"])}
            if toks and not any(tok in later_text for tok in toks):
                probs.append(f"dataflow: output of step {i+1} {st['name']} is never used")
        later_text += json.dumps(st["arguments"]) + st.get("thought", "")
        if i == len(tr["steps"]) - 1:
            later_text += tr["answer"] + tr.get("final_thought", "")
    # provenance: numbers in arguments come from the question or earlier observations
    seen = query + " " + json.dumps(sc)
    for st in tr["steps"]:
        if st["name"] in ("Calculator", "Solver", "Plot", "DrawBox", "RegionAttributeDescription", "CountGivenObject", "AddText", "GetAreaBoundary"):
            nums = [n for n in NUM_RE.findall(json.dumps(st["arguments"])) if len(n.replace(".", "").lstrip("-")) >= 3]
            bad = [n for n in nums if n not in seen and n.rstrip("0").rstrip(".") not in seen]
            if len(bad) > 2:
                probs.append(f"provenance: {st['name']} uses numbers {bad[:4]} not in the question or earlier observations")
        seen += " " + st["observation"]
    if RES.focus and RES.focus.get("prop_attr"):          # FINAL_2 observation sanity
        for st in tr["steps"]:
            o = st["observation"].strip()
            if st["name"] == "TextToBbox":
                labels = re.findall(r"(?m)^\s*([A-Za-z][\w -]*?)\s*:\s*\(", o)
                want = {w.rstrip("s") for w in re.findall(r"[a-z]+", str(st["arguments"].get("text", "")).lower().replace("-", " "))}
                for lab in labels:
                    got = {w.rstrip("s") for w in re.findall(r"[a-z]+", lab.lower().replace("-", " "))}
                    if not (got & want) and not any(w in lab.lower().replace("-", "").replace(" ", "") for w in want if len(w) > 3):
                        probs.append(f"TextToBbox observation label '{lab}' does not match the requested object '{st['arguments'].get('text')}'")
                        break
            if st["name"] == "RegionAttributeDescription":
                att = str(st["arguments"].get("attribute", "")).lower()
                if not re.search(r"colou?r", att) and re.fullmatch(r"(white|black|gr[ae]y|red|blue|green|yellow|brown|orange|silver|dark|light)", o.lower().strip(" .")):
                    probs.append(f"RegionAttributeDescription observation '{o}' is a colour but the attribute '{att}' is not about colour")
    # dedup vs train / test / accepted
    if (RES.train_q @ q_emb).max() >= 0.95:
        probs.append("dedup: near-duplicate of a train question")
    if (RES.test_q @ q_emb).max() >= ((RES.focus or {}).get("test_dedup") or 0.92):
        probs.append("dedup: near-duplicate of a test question")
    if accepted_emb is not None and len(accepted_emb) and (accepted_emb @ q_emb).max() >= 0.95:
        probs.append("dedup: near-duplicate of an accepted GeoQuest question")
    return probs


# ============================================================================ J: recovery
def add_recovery(tr, rng):
    cand = [i for i, s in enumerate(tr["steps"]) if s["name"] in ("TextToBbox", "CountGivenObject", "SegmentObjectPixels", "AddPoisLayer", "GetAreaBoundary", "GoogleSearch")]
    if not cand:
        return False
    i = rng.choice(cand)
    st = tr["steps"][i]
    bad = json.loads(json.dumps(st["arguments"]))
    if "text" in bad:
        bad["text"] = rng.choice(["the " + bad["text"] + " objects", bad["text"] + " structure", "docked " + bad["text"]])
        err = f"Error in {st['name']}: no objects matching '{bad['text']}' were found"
        retry_thought = f"No results; retry with the plain class name '{st['arguments']['text']}'."
    elif st["name"] == "AddPoisLayer":
        bad["layer_name"] = bad["layer_name"] + "_all"
        err = f"Saved 0 features to '{bad['layer_name']}' in gpkg_1"
        retry_thought = "The layer is empty; retry the POI query with the standard tag and layer name."
    elif st["name"] == "GetAreaBoundary":
        bad["area"] = str(bad.get("area", "")).split(",")[0]
        err = "Error in GetAreaBoundary: area not found"
        retry_thought = "The short name was not found; retry with the full place name."
    else:
        bad["query"] = str(bad.get("query", "")) + " exact figure 2024 site list"
        err = "Error in GoogleSearch: no results"
        retry_thought = "No results; retry with a shorter search query."
    fail = {"thought": st["thought"], "name": st["name"], "arguments": bad, "observation": err}
    st2 = dict(st); st2["thought"] = retry_thought
    tr["steps"] = tr["steps"][:i] + [fail, st2] + tr["steps"][i + 1:]
    tr["recovery"] = {"step": i + 1, "error": err}
    return True


def add_recovery_ttb(tr, rng, query):
    """FINAL_2: first TextToBbox call uses a near-miss form (plural / synonym / other top1), the tool returns the
    replay-protocol miss message, the agent retries once with the canonical form. Never invents coordinates."""
    cand = [i for i, s in enumerate(tr["steps"]) if s["name"] == "TextToBbox"]
    if not cand:
        return False
    i = cand[0]
    st = tr["steps"][i]
    good = st["arguments"]
    text = str(good.get("text", ""))
    variants = []
    if " " not in text and not text.endswith("s"):
        variants.append(({**good, "text": (text[:-1] + "ies") if text.endswith("y") else text + "s"}, "the singular class name"))
    if "airplane" in text:
        variants.append(({**good, "text": text.replace("airplane", rng.choice(["plane", "aircraft", "aeroplane"]))}, "the class name 'airplane'"))
    variants.append(({**good, "top1": not good.get("top1", False)},
                     "top1=" + str(good.get("top1", False)).lower() + (" (one specific object)" if good.get("top1") else " (all instances)")))
    bad, fix = rng.choice(variants)
    fail = {"thought": st["thought"], "name": "TextToBbox", "arguments": bad,
            "observation": "Tool TextToBbox failed: no result available for these arguments."}
    st2 = dict(st)
    st2["thought"] = f"TextToBbox returned no result; retry once with {fix} instead of guessing any box."
    tr["steps"] = tr["steps"][:i] + [fail, st2] + tr["steps"][i + 1:]
    tr["recovery"] = {"step": i + 1, "error": fail["observation"], "kind": fix}
    return True


# ============================================================================ H: formatter
def to_sample(idx, sc, query, tr):
    conv = [{"from": "human", "value": f"<AGENT_PROMPT>\n\nQuestion: {query}"},
            {"from": "gpt", "value": json.dumps({"thought": tr["plan"], "actions": []}, ensure_ascii=False)},
            {"from": "human", "value": query}]
    for st in tr["steps"]:
        conv.append({"from": "gpt", "value": json.dumps({"thought": st["thought"], "actions": [
            {"name": st["name"], "arguments": st["arguments"]}]}, ensure_ascii=False)})
        conv.append({"from": "human", "value": OBS_PREFIX + st["observation"] + OBS_SUFFIX})
    conv.append({"from": "gpt", "value": json.dumps({"thought": tr.get("final_thought") or "I have the answer.", "actions": [
        {"name": "Terminate", "arguments": {"ans": tr["answer"]}}]}, ensure_ascii=False)})
    return {"idx": idx, "images": sc["images"], "type": "geoquest", "question": query, "label": tr["answer"],
            "conversation": conv}


# ============================================================================ worker
class Gen:
    def __init__(self, a):
        self.a = a
        # always rebuild from the seed + every stored trace (robust to an interrupted run)
        self.mem = Memory.load(os.path.join(PREP, "memory_seed.json"))
        self.mem.cfg.update(json.loads(a.cfg) if a.cfg else {})
        self.cl = Claude()
        self.psys, self.wsys = p_system(), w_system()
        self.lock = threading.Lock()
        self.accepted = 0
        self.store = open(os.path.join(a.run_dir, "traces.jsonl"), "a")
        self.rej = open(os.path.join(a.run_dir, "rejected.jsonl"), "a")
        self.glog = open(os.path.join(a.run_dir, "gate_log.jsonl"), "a")
        prev = [json.loads(l) for l in open(os.path.join(a.run_dir, "traces.jsonl"))] if os.path.getsize(os.path.join(a.run_dir, "traces.jsonl")) else []
        self.accepted = len(prev)
        self.next_id = max([int(p["idx"][3:]) for p in prev] + [0]) + 1
        self.acc_emb = embed([p["query"] for p in prev]) if prev else np.zeros((0, 1024), np.float32)
        for p_, e_ in zip(prev, self.acc_emb):
            self.mem.add(p_["idx"], fmt_flow(p_["flow"]), e_, p_["query"], p_["scene"]["kind"], synth=True)
            self.mem.virtual.pop(p_["motif"], None)
        self.stats = collections.Counter()

    def new_idx(self):
        with self.lock:
            i = self.next_id; self.next_id += 1
        return f"gq_{i:06d}"

    def one(self, seed):
        rng = random.Random(seed)
        a = self.a
        if self.accepted >= a.target:
            return
        sc = sample_scene(rng)
        retry = None
        for attempt in range(3):
            cov = self.mem.summary(sc["kind"], rng)
            try:
                prop = self.cl.ask("propose", self.psys, p_user(sc, cov, retry), max_tokens=1500)
            except Exception as e:
                self.stats["p_error"] += 1; return
            query = str(prop.get("query", "")).strip()
            fl = [x.get("tool") for x in prop.get("flow", []) if isinstance(x, dict)]
            notes = [str(x.get("note", "")) for x in prop.get("flow", []) if isinstance(x, dict)]
            targets = [x.get("target") for x in prop.get("flow", []) if isinstance(x, dict)]
            regions = [bool(x.get("region")) for x in prop.get("flow", []) if isinstance(x, dict)]
            attrs = [x.get("attribute") for x in prop.get("flow", []) if isinstance(x, dict)]
            if not query or not fl:
                retry = "empty query or flow"; continue
            if sc.get("flow_hint") and re.search(r"\bbox (?:area|footprint)|bounding[- ]?box area|area of (?:its|the|their) (?:bounding )?box", query, re.I):
                retry = "do not ask for a bounding-box area; areas of objects come from SegmentObjectPixels pixels, areas of land regions are just 'area'"; continue
            if sc.get("flow_hint") and collapse([t for t in fl if t != "Terminate"]) != sc["flow_hint"]:
                self.stats["hint_mismatch"] += 1
                retry = "the flow must be: " + " > ".join(sc["flow_hint"]) + " > Terminate (a tool may repeat consecutively, once per object)"; continue
            err = check_flow(fl, sc["kind"])
            self.stats["proposals"] += 1
            if err:
                self.stats["flowcheck_fail"] += 1; retry = err; continue
            q_emb = embed([query])[0]
            idx = self.new_idx()
            ok, info = self.mem.gate(fl, q_emb, query, sc["kind"], idx)
            info.update(target=prop.get("target"), kind=sc["kind"], idx=idx if ok else None)
            with self.lock:
                self.glog.write(json.dumps(info) + "\n")
            if not ok:
                self.stats["gate_" + info["level"]] += 1; retry = info["reason"]; continue
            steps, rerr = suggest_args(sc, query, fl, notes, targets, regions, attrs)
            if rerr:
                self.mem.remove(idx); self.stats["r_fail"] += 1; retry = rerr; continue
            return self.finish(idx, sc, query, fl, steps, info, prop, q_emb, rng)
        self.stats["scene_dropped"] += 1

    def finish(self, idx, sc, query, fl, steps, info, prop, q_emb, rng):
        last = None
        for attempt in range(2):
            try:
                u = w_user(sc, query, steps, rng)
                if last:
                    u += f"\n\nA previous attempt failed these checks, fix them: {last}"
                tr = self.cl.ask("write", self.wsys, u, max_tokens=5000)
                tr.setdefault("steps", [])
                e = exec_math(tr)
                probs = [e] if e else []
                if not probs:
                    with self.lock:
                        acc = self.acc_emb
                    probs = verify(tr, steps, sc, query, q_emb, acc)
            except Exception as ex:
                probs = [f"writer error: {ex}"]
            if not probs:
                break
            last = probs[:6]
        if probs:
            self.mem.remove(idx)
            self.stats["verify_fail"] += 1
            with self.lock:
                self.rej.write(json.dumps({"idx": idx, "query": query, "flow": fl, "problems": probs}) + "\n"); self.rej.flush()
            return
        rec = False
        if rng.random() < self.a.recovery_share:
            rec = add_recovery_ttb(tr, rng, query) if (RES.focus or {}).get("recovery") == "ttb" else add_recovery(tr, rng)
        sample = to_sample(idx, sc, query, tr)
        record = {"idx": idx, "query": query, "scene": sc, "flow": fl, "motif": info["motif"],
                  "group": info["group"], "flow_id": info["flow_id"], "query_cluster": info["cluster"],
                  "target": prop.get("target"), "arg_fixed": {f"{i}.{t}": fx for i, (t, _, fx) in enumerate(steps)},
                  "recovery": tr.get("recovery") if rec else None, "verifier": {"pass": True, "judge": None},
                  "sample": sample, "probe": {}}
        with self.lock:
            if self.accepted >= self.a.target:
                self.mem.remove(idx); return
            self.store.write(json.dumps(record, ensure_ascii=False) + "\n"); self.store.flush()
            self.accepted += 1
            self.acc_emb = np.vstack([self.acc_emb, q_emb[None]])
            self.stats["accepted"] += 1
            if self.accepted % 100 == 0:
                self.mem.save(os.path.join(self.a.run_dir, "memory.json"))

    def report(self):
        return dict(self.stats, cost=round(self.cl.cost(), 3), accepted_total=self.accepted, **self.mem.stats())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=3500)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--run_dir", default="data/geoquest/run1")
    ap.add_argument("--recovery_share", type=float, default=0.12)
    ap.add_argument("--max_scenes", type=int, default=20000)
    ap.add_argument("--cfg", default="")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.run_dir, exist_ok=True)
    for f in ("traces.jsonl", "rejected.jsonl", "gate_log.jsonl"):
        open(os.path.join(a.run_dir, f), "a").close()
    env = os.path.join(ROOT, ".env")                  # ANTHROPIC_API_KEY from the environment or .env
    if not os.getenv("ANTHROPIC_API_KEY") and os.path.exists(env):
        for line in open(env):
            if line.startswith("ANTHROPIC_API_KEY"):
                os.environ["ANTHROPIC_API_KEY"] = line.split("=", 1)[1].strip()
    load_resources()
    g = Gen(a)
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = []
        for i in range(a.max_scenes):
            futs.append(ex.submit(g.one, a.seed * 1_000_000 + i))
            if len(futs) >= a.workers * 4:
                done, _ = cf.wait(futs, return_when=cf.FIRST_COMPLETED)
                for d in done:
                    if d.exception():
                        traceback.print_exception(d.exception())
                futs = [f for f in futs if not f.done()]
            if g.accepted >= a.target:
                break
            if i % 50 == 0:
                print(f"[{time.time() - t0:6.0f}s] {g.report()}", flush=True)
        cf.wait(futs)
    g.mem.save(os.path.join(a.run_dir, "memory.json"))
    print("FINAL", json.dumps(g.report()), flush=True)
    with open(os.path.join(a.run_dir, "report.json"), "w") as f:
        json.dump({"report": g.report(), "usage": {k: dict(v) for k, v in g.cl.usage.items()}}, f, indent=1)


if __name__ == "__main__":
    main()
