"""Multi-turn RL environment = the e2e harness in replay mode, one turn at a time.

One Episode = one sample played by the policy, exactly as tool_server/tf_eval does it in e2e:
  - system prompt RS_AGENT_PROMPT, first user turn = the question
  - at most MAX_ROUNDS + 1 model turns; a Terminate action ends the episode
  - the first action of a turn is answered by the replay cache (SampleReplay, final replay protocol)
  - next user turn = the harness's observation text, or the question again if no action parsed
  - the harness's own checks (image required, ChangeDetection needs 2 images, unknown tool)
  - tool text clipped to 3000 characters
No tool server and no model are called here.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from tool_server.tool_workers.cache_manager.replay_cache_manager import SampleReplay, TOOL_RULES  # noqa: E402
from tool_server.tf_eval.utils.rs_agent_prompt import RS_AGENT_PROMPT  # noqa: E402

MAX_ROUNDS = 15
MAX_TOOL_TEXT_CHARS = 3000
ACTIONS_PATTERN = r'"actions"\s*:\s*(\[(?:[^\[\]]|\[(?:[^\[\]]|\[(?:[^\[\]]|\[[^\[\]]*\])*\])*\])*\])'
# same lists as base_inferencer.py / task.py
IMAGE_REQUIRED_TOOLS = {"OCR", "DrawBox", "AddText", "TextToBbox", "CountGivenObject", "ImageDescription",
                        "RegionAttributeDescription", "ChangeDetection", "SegmentObjectPixels", "ObjectDetection",
                        "GetBboxFromGeotiff", "DisplayOnGeotiff"}
GEN_TOOLS = {"DrawBox", "AddText", "Plot", "DisplayOnMap", "ShowIndexLayer", "DisplayOnGeotiff"}


def extract_actions(text):
    m = re.search(ACTIONS_PATTERN, text or "")
    if not m:
        return None, "No action found."
    try:
        return json.loads(m.group(1)), None
    except Exception:
        return None, "Invalid action format."


def first_action(text):
    actions, _ = extract_actions(text)
    return actions[0] if actions and isinstance(actions[0], dict) else None


def final_answer(text):
    a = first_action(text)
    if a and a.get("name") == "Terminate" and isinstance(a.get("arguments"), dict) and "ans" in a["arguments"]:
        ans = a["arguments"]["ans"]
        return ans.strip() if isinstance(ans, str) else json.dumps(ans)
    return ""


def gold_tools(sample):
    """Tool names of the reference trajectory (without Terminate)."""
    names = [(first_action(t["value"]) or {}).get("name") for t in sample["conversation"] if t["from"] == "gpt"]
    return [n for n in names if n and n != "Terminate"]


def label_of(sample):
    return sample.get("label") or final_answer(sample["conversation"][-1]["value"])


def is_generative(sample):
    """Generation task = the reference ends with a drawing/map tool (official Gen. definition)."""
    names = gold_tools(sample)
    return bool(names) and names[-1] in GEN_TOOLS


class Episode:
    def __init__(self, sample):
        self.sample = sample
        self.question = sample["conversation"][0]["value"].split("\n\nQuestion:", 1)[1].strip()
        self.images = sample.get("images") or []
        self.replay = SampleReplay(sample["conversation"])
        self.messages = [{"role": "system", "content": RS_AGENT_PROMPT}, {"role": "user", "content": self.question}]
        self.round = 0
        self.done = False
        self.tool_calls = []  # (name, error_code)
        self.answer = ""

    def step(self, model_text):
        """Append the model's turn and the environment's reply (unless the episode ends)."""
        self.round += 1
        self.messages.append({"role": "assistant", "content": model_text})
        a = first_action(model_text)
        if self.round > MAX_ROUNDS or (a and a.get("name") == "Terminate" and "arguments" in a):
            self.done = True
            self.answer = final_answer(model_text)
            return
        actions, parse_error = extract_actions(model_text)
        if actions and isinstance(actions[0], dict) and "name" in actions[0] and "arguments" in actions[0]:
            name, args = actions[0]["name"], actions[0]["arguments"]
            res = self._call(name, args)
            text = res.get("text")
            if isinstance(text, str) and len(text) > MAX_TOOL_TEXT_CHARS:
                text = text[:MAX_TOOL_TEXT_CHARS] + " ... "
            self.tool_calls.append((name, res.get("error_code", 1)))
            nxt = f"OBSERVATION:\n{name} model outputs: {text}\nPlease summarize the model outputs and answer my first question."
        else:  # no valid action: the harness repeats the question (with the parse error after round 1)
            parse_error = parse_error or "Invalid action format."
            nxt = self.question if self.round == 1 else f"{parse_error} {self.question}"
        self.messages.append({"role": "user", "content": nxt})

    def _call(self, name, args):
        if name not in TOOL_RULES:
            return {"text": f"There is no tool named {name}.", "error_code": 1}
        if name in IMAGE_REQUIRED_TOOLS and not self.images:
            return {"text": "Valid image is required for tool", "error_code": 1}
        if name == "ChangeDetection" and len(self.images) != 2:
            return {"text": "Tool ChangeDetection failed : ChangeDetection requires at least two images: [pre_image, post_image]",
                    "error_code": 1}
        params = {k: v for k, v in (args if isinstance(args, dict) else {}).items()
                  if k not in ("image", "pre_image", "post_image", "gpkg", "geotiff")}  # the harness fills these
        try:
            return self.replay.call(name, params)[0]
        except Exception as e:
            return {"text": f"Tool {name} failed : {e}", "error_code": 1}

    def gen_success(self):
        """Official Gen. rule: same last tool as the reference, and it succeeded."""
        gold = gold_tools(self.sample)
        return bool(self.tool_calls and gold) and self.tool_calls[-1] == (gold[-1], 0)

    def served(self):
        return sum(1 for _, c in self.tool_calls if c == 0)
