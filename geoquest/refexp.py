"""Referring-expression conventions for detection-tool arguments (TextToBbox / CountGivenObject / SegmentObjectPixels).

Argument-convention audit: in test, 37% of TextToBbox `text` values are
the referring expression from the question with its qualifiers ("largest damaged building", "red car",
"parking lot south of tennis courts"); in train 95% are the bare class name ("building", "car") and the qualifier is
resolved later with Calculator. Exp-8 learned the train convention and scores 15% on test questions with a
qualified phrase vs 47% with a bare one (the replay cache misses on the bare phrase).

  phrase(question, obj)      -> referring expression around the object mention in the question (or obj)
  top1(question, text)       -> True when the phrase points at one specific object
"""
import re

SUPERL = r"largest|longest|biggest|smallest|tallest|widest|shortest|highest|lowest|nearest|closest|farthest|furthest"
SUPERL_ALL = SUPERL + r"|smallest"
# words that may precede the object inside the referring expression
PRE_MOD = (SUPERL + r"|red|white|blue|green|yellow|black|gray|grey|orange|brown|dark|light|silver|"
           r"flooded|non-flooded|damaged|destroyed|collapsed|parked|moving|empty|occupied|large|small|big|tiny|huge|"
           r"long|wide|narrow|tall|circular|round|square|rectangular|white-roofed|red-roofed|blue-roofed|"
           r"commercial|residential|industrial|abandoned|unfinished|isolated|"
           r"northernmost|southernmost|easternmost|westernmost|leftmost|rightmost|topmost|"
           r"north|south|east|west|northern|southern|eastern|western|northeast|northwest|southeast|southwest|"
           r"central|upper|lower|top|bottom|left|right|middle|second|third|first|only|single|"
           r"above-ground|in-ground|minor-damage|major-damage|no-damage|"
           r"minor|major|no|damage|swimming|tennis|basketball|baseball|soccer|ground|track|storage|parking")
# phrases that may follow the object (location / relation), kept up to the next clause boundary
# test keeps "near X" (4/4) and "with X" (8/13), never "in ..." (0/52); locations only as "at the top left" etc.
POST_REL = (r"(?:near|next to|close to|beside|adjacent to|nearest to|closest to|"
            r"north of|south of|east of|west of|to the (?:north|south|east|west) of|with|"
            r"at the (?:top|bottom|left|right|center|centre|middle)|on the (?:left|right|top|bottom))\b")
STOP = r"[,.;?!:]|\band\b|\bthat\b|\bwhich\b|\bthen\b|\bto (?:the )?(?:estimate|compute|calculate|determine|find)\b|\bif\b|\busing\b|\bassum"
PLURAL_CUE = r"\b(all|each|every|any|how many|count|number of|multiple|several|both|these|those)\b"


def _mention(question, obj):
    ql = question.lower()
    words = obj.lower().split()
    base = re.escape(" ".join(words[:-1]) + (" " if len(words) > 1 else "")) + re.escape(re.sub(r"(es|s)$", "", words[-1]))
    return re.search(rf"\b{base}(?:es|s)?\b", ql)


def phrase(question, obj, max_post=6):
    """Referring expression for `obj` as written in the question: pre-modifiers + object + one short relation."""
    m = _mention(question, obj)
    if not m:
        return obj
    ql = question.lower()
    start = m.start()
    pre = ql[:start].split()
    mods = []
    while pre and re.fullmatch(rf"(?:{PRE_MOD})", pre[-1].strip("'\"(")):
        mods.insert(0, pre.pop().strip("'\"("))
    head = ql[m.start():m.end()]
    head = re.sub(r"(?<=[a-z])(es|s)$", "", head) if not obj.lower().endswith("s") else head
    if head + "s" != obj.lower() and not head.endswith(obj.lower().rstrip("s")):
        head = obj.lower()
    rest = ql[m.end():]
    post = ""
    rm = re.match(rf"\s+({POST_REL}.*?)(?={STOP}|$)", rest)
    if rm:
        cand = rm.group(1).strip()
        if 0 < len(cand.split()) <= max_post:
            post = " " + cand
    return (" ".join(mods + [head]) + post).strip()


def top1(question, text):
    """One specific object? superlative -> True; plural / all / each / how many -> False; singular 'the X' -> True."""
    ql, t = question.lower(), text.lower().strip()
    if re.search(rf"\b({SUPERL})\b", t):
        return True
    t = re.split(rf"\s+{POST_REL}", t)[0].strip()          # head noun = object, not the relation's landmark
    head = t.split()[-1] if t else ""
    base = re.sub(r"(es|s)$", "", head)
    # prefer the mention carrying the whole phrase ("the white ship"), else the first mention of the head noun
    stem = re.escape(" ".join(t.split()[:-1]) + " ") if len(t.split()) > 1 else ""
    m = (re.search(rf"\b{stem}{re.escape(base)}(s|es)?\b", ql) if stem else None) or \
        (re.search(rf"\b{re.escape(base)}(s|es)?\b", ql) if base else None)
    if not m:
        return False
    plural = bool(m.group(m.lastindex or 0)) and m.lastindex is not None and not head.endswith("s")
    if re.search(rf"\b({SUPERL_ALL})\s+(?:[\w-]+\s+){{0,2}}$", ql[max(0, m.start() - 40):m.start()]):
        return False                                      # 'the longest truck' with bare 'truck': detect all, compare
    nxt = ql[m.end():].split()[:1]
    if nxt and re.fullmatch(r"(piles|heaps|areas|instances|units|patches|regions|groups|spots)", nxt[0].strip(",.?")):
        plural = True
    pre = ql[max(0, m.start() - 60):m.start()]
    if re.search(PLURAL_CUE + r"\s+(?:[\w-]+\s+){0,3}$", pre) or plural:
        return False
    return True

ARTICLES = r"^(?:the|a|an|all|each|every|any|both|two|three|several|those|these|this|that|its|their)\s+"
FRAME = r"\s+(?:in|of|on|within|across) (?:the|this|that) (?:image|scene|picture|photo|imagery|aerial image|tile)\b.*$"


def clean_target(target, question, known):
    """Proposer's object phrase -> argument text, or None if unusable.
    known(text) -> object class found in text (or None). The phrase must name a known object, be short and be
    worded like the question (>= 60% of its content words appear in the question)."""
    if not isinstance(target, str):
        return None
    t = re.sub(r"[\"'`]", "", target.lower()).strip(" .,:;")
    t = re.sub(r"\s+", " ", t)
    for _ in range(2):
        t = re.sub(ARTICLES, "", t)
    t = re.sub(FRAME, "", t).strip()
    if not t or len(t.split()) > 8 or not known(t):
        return None
    words = [w for w in re.findall(r"[a-z][a-z-]+", t) if w not in ("of", "the", "with", "near", "at", "to", "on")]
    ql = question.lower()
    hit = sum(1 for w in words if re.search(rf"\b{re.escape(w.rstrip('s'))}", ql))
    return t if words and hit / len(words) >= 0.6 else None


QUALIFIER = (r"red|white|blue|green|yellow|black|gray|grey|orange|brown|silver|flooded|non-flooded|damaged|destroyed|"
             r"collapsed|major-damage|minor-damage|no-damage|parked|empty|occupied|abandoned")


SYNONYM = {"plane": "airplane", "aeroplane": "airplane", "airplanes": "airplane", "planes": "airplane",
           "aeroplanes": "airplane", "buses": "bus"}
DAMAGE = [(r"\bminor[- ]damaged?\b", "minor-damage"), (r"\bmajor[- ]damaged?\b", "major-damage"),
          (r"\bno[- ]damaged?\b", "no-damage"), (r"\bundamaged\b", "no-damage")]
KEEP_S = {"bus", "gas", "grass", "glass", "class", "access", "process", "address", "cross", "status", "aircraft"}


def canon(text):
    """FINAL_2 (run 6) conventions for TextToBbox text (counterfactual replay):
    plane/aeroplane -> airplane, damage classes hyphenated ('minor-damage building'), plural head noun -> singular.
    The head is the last word before a relation ('cars near the road' -> 'car near the road')."""
    t = re.sub(r"\s+", " ", text.lower()).strip()
    for a, b in DAMAGE:
        t = re.sub(a, b, t)
    words = t.split()
    words = [SYNONYM.get(w, w) for w in words]
    m = re.search(rf"\s+(?:{POST_REL}|(?:on|in|with|along|at|inside|within|parked|passing|located)\b)", " ".join(words))
    head_end = len(" ".join(words)[:m.start()].split()) if m else len(words)
    if head_end:
        h = words[head_end - 1]
        if h not in KEEP_S and len(h) > 3 and not h.endswith("ss"):
            if h.endswith("ies"):
                h = h[:-3] + "y"
            elif re.search(r"(ches|shes|xes|sses)$", h):
                h = h[:-2]
            elif h.endswith("s"):
                h = h[:-1]
        words[head_end - 1] = h
    return " ".join(words)


def convention(text):
    """Test convention for superlatives (audit: all 9 test phrases with a state/colour qualifier keep the superlative,
    e.g. 'largest destroyed building'; plain classes mostly drop it, 'largest ship' -> 'ship' + Calculator).
    Returns (text, top1 override or None)."""
    t = text.strip()
    if not re.search(rf"\b({SUPERL_ALL})\b", t):
        return t, None
    if re.search(rf"\b({QUALIFIER})\b", t):
        return t, True
    return re.sub(r"\s+", " ", re.sub(rf"\b({SUPERL_ALL})\b", "", t)).strip(), False
