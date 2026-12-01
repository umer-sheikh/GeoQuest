"""
Replay cache: answer every tool call from the reference trajectory stored in
test.json instead of running the tool. No tool code, tool server, GPU, image or
GeoPackage is touched.

For each sample, the recorded (tool, arguments) -> observation pairs of its
reference conversation form the cache. A model call is served when it matches a
recorded call of the same sample under the per-tool rule below; otherwise it is
a miss and returns error_code=1, exactly like a failed tool in the live harness.

Match rules (tool -> how arguments are compared):
  key      normalized key arguments must be equal (case, spacing, punctuation,
           number formatting, key order and default values are ignored;
           layer names are resolved through the names the model itself chose)
  calc     Calculator: same normalized expression, or an expression with the
           same numeric value as a recorded one (the recorded output is returned).
           On a miss the real Calculator tool runs (calc_exec.py: the official
           worker's safe_eval in a sandboxed subprocess); see CALC_MODE
  code     Solver: same code after stripping fences/whitespace. On a miss the real
           Solver tool runs (solver_exec.py: official worker semantics in a sandboxed
           subprocess); see SOLVER_EXEC
  fuzzy    free-text instruction/question: best recorded text with
           text_similarity >= FUZZY_THRESHOLD (character similarity or share of
           the recorded text's content words present in the model's text)
  any      arguments do not change the recorded output (the tool only reads the
           sample image, or renders a placeholder image): any call is served

Order of use: unused recorded calls first, so repeated tools (e.g. two
AddPoisLayer calls) consume the trajectory in order; an identical re-call
replays the already-used entry (tools are deterministic).
"""
import ast
import json
import math
import operator
import os
import re
from difflib import SequenceMatcher

from tool_server.utils.server_utils import build_logger

logger = build_logger("replay_cache_manager")

ACTIONS_PATTERN = r'"actions"\s*:\s*(\[(?:[^\[\]]|\[(?:[^\[\]]|\[(?:[^\[\]]|\[[^\[\]]*\])*\])*\])*\])'
OBS_PREFIX = "OBSERVATION:\n"
OBS_SUFFIX = "\nPlease summarize the model outputs and answer my first question."
FUZZY_THRESHOLD = 0.6
# Cache first, real tool on a miss, for the two tools that are pure functions of their
# arguments (no image, GeoPackage, GPU or network): Calculator and Solver.
# REPLAY_CALC_MODE: tool  = run the official Calculator code (default)
#                   arith = restricted arithmetic evaluator (earlier replay protocol)
#                   off   = a miss is a tool error
# REPLAY_CALC_FALLBACK=0 is kept as an alias for REPLAY_CALC_MODE=off.
CALC_MODE = os.getenv("REPLAY_CALC_MODE", "tool" if os.getenv("REPLAY_CALC_FALLBACK", "1") != "0" else "off")
# REPLAY_SOLVER_EXEC=1 (default): run the official Solver code on a miss; 0 = a miss is a tool error
SOLVER_EXEC = os.getenv("REPLAY_SOLVER_EXEC", "1") == "1"

# tool -> (rule, key arguments compared under rule "key"/"fuzzy")
TOOL_RULES = {
    "GetAreaBoundary":            ("fuzzy", ["area", "buffer_m"]),     # buffer must be equal, place name fuzzy
    "AddPoisLayer":               ("key",   ["query"]),
    "ComputeDistance":            ("key",   ["src_layer", "tar_layer", "top"]),
    "AddIndexLayer":              ("key",   ["index_type", "year", "month"]),
    "ComputeIndexChange":         ("key",   ["index_type", "layer1_name", "layer2_name"]),
    "TextToBbox":                 ("key",   ["text", "top1"]),
    "CountGivenObject":           ("key",   ["text", "bbox"]),
    "SegmentObjectPixels":        ("key",   ["text", "flag"]),
    "RegionAttributeDescription": ("fuzzy", ["bbox", "attribute"]),   # bbox must be equal, attribute fuzzy
    "ChangeDetection":            ("fuzzy", ["text"]),
    "GoogleSearch":               ("fuzzy", ["query", "k"]),          # k must be equal, query fuzzy
    "Calculator":                 ("calc",  ["expression"]),
    "Solver":                     ("code",  ["command"]),
    "ObjectDetection":            ("any",   []),
    "OCR":                        ("any",   []),
    "ImageDescription":           ("any",   []),
    "GetBboxFromGeotiff":         ("any",   []),
    "DrawBox":                    ("any",   []),
    "AddText":                    ("any",   []),
    "Plot":                       ("any",   []),
    "DisplayOnMap":               ("any",   []),
    "ShowIndexLayer":             ("any",   []),
    "DisplayOnGeotiff":           ("any",   []),
}
FUZZY_FIELD = {"GetAreaBoundary": "area", "RegionAttributeDescription": "attribute", "ChangeDetection": "text", "GoogleSearch": "query"}
DEFAULTS = {"buffer_m": 0, "top": None, "top1": False, "month": None, "bbox": None, "k": None, "flag": False}
LAYER_REF_KEYS = ["src_layer", "tar_layer", "layer1_name", "layer2_name"]
CREATES_LAYER = {"AddPoisLayer": "layer_name", "AddIndexLayer": "layer_name", "ComputeIndexChange": "diff_layer_name"}
NEEDS_BOUNDARY = {"AddPoisLayer", "AddIndexLayer"}


def extract_action(text):
    m = re.search(ACTIONS_PATTERN, text or "")
    if not m:
        return None
    try:
        actions = json.loads(m.group(1))
    except Exception:
        return None
    return actions[0] if actions and isinstance(actions[0], dict) else None


def norm(v):
    """Canonical form used for comparing argument values."""
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 4)
    if isinstance(v, str):
        s = v.strip()
        if re.fullmatch(r"[\s()\[\],.\d+-]+", s) and re.search(r"\d", s):   # numbers / bbox strings
            return tuple(round(float(n), 2) for n in re.findall(r"-?\d+(?:\.\d+)?", s))
        low = s.lower()
        if low in ("true", "false"):
            return low == "true"
        return re.sub(r"[\W_]+", "", low)        # as CacheManager.normalize_name: "Tennis-Court" == "tenniscourt"
    if isinstance(v, dict):
        return tuple(sorted((norm(k), norm(x)) for k, x in v.items()))
    if isinstance(v, (list, tuple)):
        return tuple(norm(x) for x in v)
    return v


STOPWORDS = {"a", "an", "the", "of", "in", "on", "at", "for", "to", "and", "or", "is", "are", "was", "were",
             "what", "which", "how", "me", "please", "tell", "find", "show", "give", "this", "that", "image"}


def text_similarity(query, ref):
    """max(character similarity, share of the recorded text's content words found in the query)."""
    def words(t):
        return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", str(t).lower()) if w not in STOPWORDS}
    q, r = words(query), words(ref)
    containment = len(q & r) / len(r) if r else 0.0
    ratio = SequenceMatcher(None, " ".join(sorted(q)), " ".join(sorted(r))).ratio()
    return max(containment, ratio)


def norm_code(code):
    code = str(code).strip().strip("`")
    code = re.sub(r"^python\s*\n", "", code)
    return re.sub(r"\s+", "", code)


_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_CMPOPS = {ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Lt: operator.lt, ast.LtE: operator.le,
           ast.Eq: operator.eq, ast.NotEq: operator.ne}
# same names the official Calculator worker (safe_eval) exposes: math.*, bare math names, max/min/round/sum
_NAMES = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
_NAMES.update(max=max, min=min, round=round, sum=sum)


def arith_eval(expr):
    """Evaluate a pure arithmetic expression with the official Calculator's vocabulary,
    without eval(): only numbers, + - * / // % **, comparisons, tuples/lists and the
    allowed functions. Raises ValueError on anything else."""
    def name_of(n):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "math":
            return n.attr if n.attr in math.__dict__ else None
        return n.id if isinstance(n, ast.Name) else None

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _BINOPS:
            l, r = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(r) > 64:
                raise ValueError("exponent too large")
            return _BINOPS[type(n.op)](l, r)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in _CMPOPS:
            return _CMPOPS[type(n.ops[0])](ev(n.left), ev(n.comparators[0]))
        if isinstance(n, ast.Tuple):
            return tuple(ev(x) for x in n.elts)
        if isinstance(n, ast.List):
            return [ev(x) for x in n.elts]
        if isinstance(n, (ast.Name, ast.Attribute)):
            v = _NAMES.get(name_of(n))
            if isinstance(v, (int, float)):
                return v
        if isinstance(n, ast.Call) and not n.keywords:
            f = _NAMES.get(name_of(n.func))
            if callable(f):
                return f(*[ev(a) for a in n.args])
        raise ValueError("unsupported expression")

    return ev(ast.parse(str(expr).strip(), mode="eval"))


def format_calc(v, expr=""):
    """Calculator output in the format recorded in test.json: a tuple is printed with
    parentheses only when the expression itself wrote them, e.g. "(a, b)" vs "a, b"."""
    if not isinstance(v, tuple):
        return f"{v}"
    try:
        node = ast.parse(str(expr).strip(), mode="eval").body
        parenthesized = isinstance(node, ast.Tuple) and node.elts and node.elts[0].col_offset > node.col_offset
    except SyntaxError:
        parenthesized = False
    return f"{v}" if parenthesized else ", ".join(f"{x}" for x in v)


def arith_value(expr):
    """Numeric value of an expression as a tuple of floats (for comparing expressions), or None."""
    try:
        v = arith_eval(expr)
    except Exception:
        return None
    if isinstance(v, (int, float)):
        return (float(v),)
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float)) for x in v):
        return tuple(float(x) for x in v)
    return None


def same_value(a, b):
    return (a is not None and b is not None and len(a) == len(b)
            and all(math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-9) for x, y in zip(a, b)))


class SampleReplay:
    """Recorded calls of one sample plus the per-episode state of the model's run."""

    def __init__(self, conversation):
        self.entries = []
        for i, turn in enumerate(conversation):
            if turn.get("from") != "gpt":
                continue
            action = extract_action(turn.get("value"))
            if not action or action.get("name") == "Terminate":
                continue
            obs = conversation[i + 1]["value"] if i + 1 < len(conversation) else ""
            if obs.startswith(OBS_PREFIX):
                obs = obs[len(OBS_PREFIX):]
            if obs.endswith(OBS_SUFFIX):
                obs = obs[: -len(OBS_SUFFIX)]
            args = action.get("arguments") if isinstance(action.get("arguments"), dict) else {}
            self.entries.append(dict(name=action.get("name"), args=args, obs=obs, used=False))
        self.alias = {}        # layer name chosen by the model -> recorded layer name
        self.layers = set()    # layers the model has created in this episode
        self.has_boundary = False

    # ---------- argument keys ----------
    def _resolve(self, layer):
        return self.alias.get(layer, layer) if isinstance(layer, str) else layer

    def _key(self, name, args, model_side):
        key = {}
        for k in TOOL_RULES[name][1]:
            v = args.get(k, DEFAULTS.get(k))
            if model_side and k in LAYER_REF_KEYS:
                v = self._resolve(v)
            if k == "index_type" and isinstance(v, str):
                v = v.upper()
            if k in ("year", "month") and v is not None:
                try:
                    v = int(v)
                except (TypeError, ValueError):
                    pass
            if k in DEFAULTS and norm(v) in (norm(DEFAULTS[k]), 0.0, "", None):
                v = DEFAULTS[k]
            key[k] = norm(v)
        return key

    # ---------- matching ----------
    def _match(self, name, args):
        cands = [e for e in self.entries if e["name"] == name]
        if not cands:
            return None, "tool_not_in_reference"
        ordered = [e for e in cands if not e["used"]] + [e for e in cands if e["used"]]
        rule = TOOL_RULES[name][0]

        if rule == "any":
            return ordered[0], "any"

        if rule == "code":
            want = norm_code(args.get("command", ""))
            for e in ordered:
                if norm_code(e["args"].get("command", "")) == want:
                    return e, "code"
            return None, "args_mismatch"

        if rule == "calc":
            expr = args.get("expression", "")
            for e in ordered:
                if norm_code(e["args"].get("expression", "")) == norm_code(expr):
                    return e, "calc_exact"
            val = arith_value(expr)
            for e in ordered:
                if same_value(val, arith_value(e["args"].get("expression", ""))):
                    return e, "calc_value"
            return None, "args_mismatch"

        want = self._key(name, args, model_side=True)
        if rule == "key":
            for e in ordered:
                if self._key(name, e["args"], model_side=False) == want:
                    return e, "key"
            return None, "args_mismatch"

        # fuzzy: the free-text field is compared by similarity, all other key fields exactly
        field = FUZZY_FIELD[name]
        best, best_score = None, 0.0
        for e in ordered:
            ref = self._key(name, e["args"], model_side=False)
            if any(ref[k] != want[k] for k in ref if k != field):
                continue
            a, b = args.get(field), e["args"].get(field)
            score = 1.0 if want[field] == ref[field] else (text_similarity(a, b) if isinstance(a, str) and isinstance(b, str) else 0.0)
            if score > best_score:
                best, best_score, best_exact = e, score, want[field] == ref[field]
        if best is not None and best_score >= FUZZY_THRESHOLD:
            return best, "key" if best_exact else f"fuzzy({best_score:.2f})"
        return None, "args_mismatch"

    # ---------- episode state ----------
    def _missing_dependency(self, name, args):
        if name in NEEDS_BOUNDARY and not self.has_boundary:
            return "GeoPackage has no area boundary; call GetAreaBoundary first."
        refs = [args.get(k) for k in LAYER_REF_KEYS if k in args]
        if name in ("DisplayOnMap", "DisplayOnGeotiff") and isinstance(args.get("layers"), list):
            refs += args["layers"]
        if name == "ShowIndexLayer":
            refs.append(args.get("layer_name"))
        missing = [r for r in refs if r is not None and r not in self.layers]
        return f"Layer(s) {missing} not found in the GeoPackage." if missing else None

    def call(self, name, args):
        """Returns (tool_response, match_info)."""
        if name not in TOOL_RULES:
            return {"text": f"There is no tool named {name}.", "error_code": 1}, "unknown_tool"
        args = args if isinstance(args, dict) else {}
        dep = self._missing_dependency(name, args)
        if dep:
            return {"text": f"Tool {name} failed: {dep}", "error_code": 1}, "missing_dependency"
        entry, how = self._match(name, args)
        if entry is None and name == "Calculator" and CALC_MODE == "tool":
            from tool_server.tool_workers.cache_manager.calc_exec import run_calculator
            res = run_calculator(args)
            return res, "calc_computed" if res["error_code"] == 0 else "calc_error"
        if entry is None and name == "Calculator" and CALC_MODE == "arith":
            try:
                return {"text": format_calc(arith_eval(args.get("expression", "")), args.get("expression", "")), "error_code": 0}, "calc_computed"
            except Exception as e:
                return {"text": f"{type(e).__name__}: {e}", "error_code": 1}, "calc_error"
        if entry is None and name == "Solver" and SOLVER_EXEC:
            from tool_server.tool_workers.cache_manager.solver_exec import run_solver
            res = run_solver(args)
            return res, "solver_computed" if res["error_code"] == 0 else "solver_error"
        if entry is None:
            return {"text": f"Tool {name} failed: no result available for these arguments.", "error_code": 1}, how

        entry["used"] = True
        obs = entry["obs"]
        if name == "GetAreaBoundary":
            self.has_boundary = True
        if name == "ComputeDistance":
            src, tar = args.get("src_layer"), args.get("tar_layer")
            ref_dist = f"{entry['args'].get('src_layer')}_to_{entry['args'].get('tar_layer')}_distances"
            own_dist = f"{src}_to_{tar}_distances"
            obs = obs.replace(ref_dist, own_dist)
            self.layers.add(own_dist)
            self.alias[own_dist] = ref_dist
        field = CREATES_LAYER.get(name)
        if field:
            ref_layer = entry["args"].get(field)
            own_layer = args.get(field, f"{args.get('index_type')}_Change" if name == "ComputeIndexChange" else None)
            if own_layer is not None:
                self.layers.add(own_layer)
                if ref_layer is not None:
                    self.alias[own_layer] = ref_layer
                    if own_layer != ref_layer:
                        obs = obs.replace(f"'{ref_layer}'", f"'{own_layer}'")
        return {"text": obs, "error_code": 0}, how


class ReplayCacheManager(object):
    """Drop-in for ToolManager + CacheManager in BaseToolInferencer (tool_mode=replay)."""

    available_tools = list(TOOL_RULES.keys())

    def __init__(self):
        self.samples = {}
        logger.info("ReplayCacheManager is initialized: tools are answered from recorded trajectories only.")

    def get_response(self, item, tool_name, params):
        idx = item.meta_data["idx"]
        if idx not in self.samples:
            self.samples[idx] = SampleReplay(item.meta_data["conversation"])
        res, how = self.samples[idx].call(tool_name, params)
        res["replay_match"] = how
        if tool_name == "GetAreaBoundary" and res["error_code"] == 0:
            res["gpkg"] = "replay.gpkg"          # handle the harness keeps for GPKG tools
        logger.info(f"[{idx}] {tool_name}: {how}")
        return res

    def release(self, idx):
        self.samples.pop(idx, None)
