"""A. Tool Contract Registry: hand-written types/preconditions + checks.

Mined argument conventions and representatives live in data/geoquest/prep/contracts.json
(built by prep_contracts.py). This module holds the hand part and the two check functions:
  check_flow(flow, scene)        -> used inside P (flow check)
  check_args(steps, scene, C)    -> used by I (argument check)
"""
import re

# Scene kinds: IMG (1 image), IMG2 (pre/post pair), GIS (no image), TIF (one GeoTIFF + GIS)
# Types: Image, BboxList, Number, Text, ImageOut, Gpkg, Layer, IndexLayer, Change, Tif
TOOLS = {
    "TextToBbox":        {"needs": ["Image"], "makes": "BboxList", "desc": "detect objects described by text; returns boxes and scores (top1 optional)"},
    "ObjectDetection":   {"needs": ["Image"], "makes": "BboxList", "desc": "detect all objects; returns boxes, labels, scores"},
    "SegmentObjectPixels": {"needs": ["Image"], "makes": "Number", "desc": "segment objects described by text; returns pixel count(s)"},
    "CountGivenObject":  {"needs": ["Image"], "makes": "Number", "desc": "count objects described by text (optionally inside a bbox)"},
    "ChangeDetection":   {"needs": ["Image", "Image"], "makes": "Text", "desc": "compare pre- and post-event images; describe/count changes", "pre": "IMG2"},
    "RegionAttributeDescription": {"needs": ["Image"], "makes": "Text", "desc": "describe an attribute (colour, material, ...) of the image or a bbox region"},
    "ImageDescription":  {"needs": ["Image"], "makes": "Text", "desc": "describe the whole image"},
    "OCR":               {"needs": ["Image"], "makes": ["Text", "BboxList"], "desc": "read text in the image with boxes"},
    "DrawBox":           {"needs": ["Image", "BboxList"], "makes": "ImageOut", "desc": "draw a bbox (with annotation) on the image"},
    "AddText":           {"needs": ["Image"], "makes": "ImageOut", "desc": "overlay text on the image at a position"},
    "Plot":              {"needs": [], "makes": "ImageOut", "desc": "matplotlib plot from python code (no images)"},
    "Calculator":        {"needs": [], "makes": "Number", "desc": "evaluate a python math expression"},
    "Solver":            {"needs": [], "makes": "Number", "desc": "run sympy python code; solution() returns a string"},
    "GoogleSearch":      {"needs": [], "makes": "Text", "desc": "web search for a fact (e.g. a price or a statistic)"},
    "GetAreaBoundary":   {"needs": [], "makes": "Gpkg", "desc": "area boundary GeoPackage by place name (optional buffer_m)", "pre": "GEO"},
    "AddPoisLayer":      {"needs": ["Gpkg"], "makes": "Layer", "desc": "add OSM POIs (tag query) inside the boundary as a layer"},
    "ComputeDistance":   {"needs": ["Layer", "Layer"], "makes": "Text", "desc": "distances between features of two layers (optional top)"},
    "DisplayOnMap":      {"needs": ["Layer"], "makes": ["ImageOut", "Image"], "desc": "render layers on a basemap"},
    "AddIndexLayer":     {"needs": ["Gpkg"], "makes": "IndexLayer", "desc": "spectral index (NDVI/NDBI/NBR) for a year (and month); class percentages"},
    "ComputeIndexChange": {"needs": ["IndexLayer", "IndexLayer"], "makes": "Change", "desc": "change between two index layers; change percentages"},
    "ShowIndexLayer":    {"needs": ["IndexLayer"], "makes": "ImageOut", "desc": "colourised PNG of an index layer"},
    "GetBboxFromGeotiff": {"needs": ["Tif"], "makes": "Gpkg", "desc": "bbox (W,S,E,N) of a GeoTIFF as area", "pre": "TIF"},
    "DisplayOnGeotiff":  {"needs": ["Layer", "Tif"], "makes": ["ImageOut", "Image"], "desc": "render layers over the GeoTIFF"},
    "Terminate":         {"needs": [], "makes": None, "desc": "final answer"},
}

SCENE_START = {"IMG": ["Image"], "IMG2": ["Image", "Image"], "GIS": [], "TIF": ["Tif"]}
IMAGE_TOOLS = {t for t, c in TOOLS.items() if "Image" in c["needs"]}


def scene_kind(sample_or_scene):
    imgs = sample_or_scene.get("images", [])
    if not imgs:
        return "GIS"
    if any(str(x).endswith((".tif", ".tiff")) for x in imgs):
        return "TIF"
    return "IMG2" if len(imgs) >= 2 else "IMG"


def check_flow(flow, kind):
    """Return None if the flow can run on a scene of this kind, else a reason string."""
    if not flow or flow[-1] != "Terminate":
        return "flow must end with Terminate"
    if "Terminate" in flow[:-1]:
        return "Terminate only as the last step"
    have = list(SCENE_START[kind])
    for i, t in enumerate(flow):
        c = TOOLS.get(t)
        if c is None:
            return f"unknown tool {t}"
        if c.get("pre") == "IMG2" and kind != "IMG2":
            return f"{t} needs a pre/post image pair; this scene has {kind}"
        if c.get("pre") == "TIF" and kind != "TIF":
            return f"{t} needs a GeoTIFF scene"
        if c.get("pre") == "GEO" and kind not in ("GIS", "TIF"):
            return f"{t} needs a place (GIS scene), not an image scene"
        need = list(c["needs"])
        for n in set(need):
            if have.count(n) < need.count(n):
                if n == "Image":
                    return f"{t} needs {need.count(n)} images; this scene has {have.count(n)}"
                what = {"Layer": "POI layer(s) from AddPoisLayer", "IndexLayer": "index layer(s) from AddIndexLayer",
                        "BboxList": "boxes from a detection step", "Gpkg": "a boundary from GetAreaBoundary",
                        "Tif": "a GeoTIFF"}.get(n, n)
                return f"{t} needs {need.count(n)} {what} before it"
        mk = c["makes"]
        if mk:
            have.extend(mk if isinstance(mk, list) else [mk])
    if len(flow) == 1:
        return "flow has no tool call before Terminate"
    # a boundary must be used by a later GIS step (otherwise the step is redundant)
    for i, t in enumerate(flow):
        if t == "GetAreaBoundary" and not any(x in ("AddPoisLayer", "AddIndexLayer") for x in flow[i + 1:]):
            return "GetAreaBoundary is only useful if a later AddPoisLayer/AddIndexLayer uses it"
        if t == "GetAreaBoundary" and "GetAreaBoundary" in flow[i + 1:]:
            nxt = flow.index("GetAreaBoundary", i + 1)
            if not any(x in ("AddPoisLayer", "AddIndexLayer") for x in flow[i + 1:nxt]):
                return "second GetAreaBoundary before the first one is used"

    return None


# ------------------------------------------------------------------ argument check (used by I)
BBOX_RE = re.compile(r"^\(\s*-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?\s*\)$")


def _type_ok(v, typ):
    if typ == "int":
        return isinstance(v, int) and not isinstance(v, bool)
    if typ == "float":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if typ == "bool":
        return isinstance(v, bool)
    if typ == "str":
        return isinstance(v, str) and v.strip() != ""
    if typ == "dict":
        return isinstance(v, dict) and len(v) > 0
    if typ == "list":
        return isinstance(v, list) and len(v) > 0
    return True


def check_args(steps, kind, C):
    """steps: [(tool, args)]. C: mined contracts (prep/contracts.json). Returns list of problems."""
    probs = []
    n_img = {"IMG": 1, "IMG2": 2}.get(kind, 0)
    layers, idx_layers = set(), set()
    rendered = set()
    for i, (t, args) in enumerate(steps):
        spec = C.get(t, {}).get("args", {})
        for k in args:
            if k not in spec:
                probs.append(f"step {i+1} {t}: unknown argument '{k}'")
        for k, s in spec.items():
            if s["required"] >= 0.999 and k not in args:
                probs.append(f"step {i+1} {t}: missing required '{k}'")
        for k, v in args.items():
            s = spec.get(k)
            if not s:
                continue
            if v is None:
                continue
            if not _type_ok(v, s["type"]):
                probs.append(f"step {i+1} {t}: '{k}' should be {s['type']}, got {type(v).__name__}")
                continue
            if s.get("closed") and v not in s["closed"] and str(v) not in map(str, s["closed"]):
                probs.append(f"step {i+1} {t}: '{k}'={v!r} not in {s['closed'][:8]}")
            if "range" in s and isinstance(v, (int, float)) and not isinstance(v, bool):
                lo, hi = s["range"]
                if not (lo <= v <= hi):
                    probs.append(f"step {i+1} {t}: '{k}'={v} outside [{lo}, {hi}]")
            if k in ("image", "pre_image", "post_image"):
                ok = {f"img_{j+1}" for j in range(n_img)} | rendered
                if v not in ok:
                    probs.append(f"step {i+1} {t}: image ref {v!r} not in {sorted(ok)}")
            if k == "bbox" and isinstance(v, str) and not BBOX_RE.match(v.strip()):
                probs.append(f"step {i+1} {t}: bbox {v!r} is not '(x1,y1,x2,y2)'")
            if k in ("src_layer", "tar_layer") and v not in layers:
                probs.append(f"step {i+1} {t}: layer {v!r} not created earlier")
            if k == "layers" and isinstance(v, list) and not set(v) <= (layers | idx_layers):
                probs.append(f"step {i+1} {t}: layers {v} not all created earlier")
            if k in ("layer1_name", "layer2_name") and v not in idx_layers:
                probs.append(f"step {i+1} {t}: index layer {v!r} not created earlier")
            if k == "layer_name" and t == "ShowIndexLayer" and v not in idx_layers:
                probs.append(f"step {i+1} {t}: index layer {v!r} not created earlier")
        if t == "AddPoisLayer" and "layer_name" in args:
            layers.add(args["layer_name"])
        if t in ("DisplayOnMap", "DisplayOnGeotiff"):
            rendered |= {"img_1", "out.tif", "tif_2"}
        if t == "ComputeDistance":
            layers.add(f"{args.get('src_layer')}_to_{args.get('tar_layer')}_distances")
        if t == "AddIndexLayer" and "layer_name" in args:
            idx_layers.add(args["layer_name"])
        if t == "ComputeIndexChange" and "diff_layer_name" in args:
            idx_layers.add(args["diff_layer_name"])
    return probs
