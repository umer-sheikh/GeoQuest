"""Shared helpers for GeoQuest: data loading, trace parsing, tool families, motifs."""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
GQ = os.path.join(DATA, "geoquest")
PREP = os.path.join(GQ, "prep")
TRAIN = os.path.join(DATA, "train.json")
TEST = os.path.join(DATA, "test.json")
EMB_MODEL = os.path.join(ROOT, "models", "Qwen3-Embedding-0.6B")

OBS_SUFFIX = "\nPlease summarize the model outputs and answer my first question."
OBS_PREFIX = "OBSERVATION:\n"
NAME_RE = re.compile(r'"name"\s*:\s*"([A-Za-z_]+)"')

# Tool -> family. GIS tools stay as themselves (each is its own family).
FAMILY = {
    "TextToBbox": "DET", "ObjectDetection": "DET", "SegmentObjectPixels": "DET",
    "CountGivenObject": "CNT", "ChangeDetection": "CHG",
    "Calculator": "MATH", "Solver": "MATH",
    "RegionAttributeDescription": "DESC", "ImageDescription": "DESC", "OCR": "DESC",
    "DrawBox": "VIS", "AddText": "VIS", "Plot": "VIS", "DisplayOnMap": "VIS",
    "DisplayOnGeotiff": "VIS", "ShowIndexLayer": "VIS", "GoogleSearch": "SEARCH",
    "Terminate": "END",
}
FAMILY_TOOLS = {}
for _t, _f in FAMILY.items():
    FAMILY_TOOLS.setdefault(_f, []).append(_t)


def family(tool):
    return FAMILY.get(tool, tool)


def load(path):
    with open(path) as f:
        return json.load(f)


def question_of(sample):
    return sample["conversation"][0]["value"].replace("<AGENT_PROMPT>\n\nQuestion:", "").strip()


def parse_gpt(value):
    try:
        return json.loads(value)
    except Exception:
        return None


def steps_of(sample):
    """[(tool, arguments, observation_text_or_None)] in order (Terminate included)."""
    conv = sample["conversation"]
    out = []
    for i, t in enumerate(conv):
        if t["from"] != "gpt":
            continue
        g = parse_gpt(t["value"])
        acts = g.get("actions", []) if g else [{"name": n, "arguments": {}} for n in NAME_RE.findall(t["value"])]
        for a in acts:
            obs = None
            if a.get("name") != "Terminate" and i + 1 < len(conv) and conv[i + 1]["from"] == "human":
                obs = clean_obs(conv[i + 1]["value"])
            out.append((a.get("name"), a.get("arguments", {}) or {}, obs))
    return out


def clean_obs(v):
    if v.startswith(OBS_PREFIX):
        v = v[len(OBS_PREFIX):]
    if v.endswith(OBS_SUFFIX):
        v = v[: -len(OBS_SUFFIX)]
    return v


def flow_of(sample):
    return tuple(s[0] for s in steps_of(sample))


def motif_of(flow):
    out = []
    for t in flow:
        f = family(t)
        if not out or out[-1] != f:
            out.append(f)
    return tuple(out)


def fmt_flow(flow):
    return "→".join(flow)


def plan_turn(sample):
    conv = sample["conversation"]
    if len(conv) > 1 and conv[1]["from"] == "gpt":
        g = parse_gpt(conv[1]["value"])
        if g and not g.get("actions"):
            return g.get("thought", "")
    return ""


def source_of(sample):
    if not sample.get("images"):
        return "GIS"
    name = os.path.basename(sample["images"][0])
    return re.split(r"[_\-\d]", name, 1)[0].lower() or "img"


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def image_list_text(images):
    """Image-count signal: '\n\nImages: img_1[, img_2]' (empty when the sample has no image)."""
    n = len(images or [])
    return "" if n == 0 else "\n\nImages: " + ", ".join(f"img_{i + 1}" for i in range(n))


def add_image_list(sample):
    """Append the image list to the question in the first human turn and to the repeated question turn."""
    tag = image_list_text(sample.get("images"))
    if not tag:
        return sample
    conv = [dict(t) for t in sample["conversation"]]
    q = conv[0]["value"].split("\n\nQuestion:", 1)[1].strip()
    conv[0]["value"] = conv[0]["value"].rstrip() + tag
    for t in conv[1:]:
        if t["from"] == "human" and t["value"].strip() == q:
            t["value"] = t["value"].rstrip() + tag
            break
    return dict(sample, conversation=conv)
