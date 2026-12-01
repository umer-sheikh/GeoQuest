"""Answer reward = the Claude judge score of the final answer (official EVAL_PROMPT, 0..1).

The prompt is read from task.py's source instead of importing task.py, because the harness
imports (datasets, box, ...) are not installed in the RL (vLLM) environment.
JUDGE_MODEL: claude-sonnet-5-5 (Exp-1) or claude-haiku-5-5 (Exp-2/3, cheaper; 96% same verdicts).
"""
import os
import re

import anthropic

TASK_PY = os.path.join(os.path.dirname(__file__), "..", "tool_server/tf_eval/tasks/rsagent/task.py")
EVAL_PROMPT = re.search(r'EVAL_PROMPT = """(.*?)"""', open(TASK_PY).read(), re.S).group(1)
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "claude-sonnet-5-5")
client = anthropic.Anthropic(max_retries=6)


def judge_score(question, gold, pred):
    """Same call and score parsing as task.py claude_evaluate / claude_score."""
    if not pred:
        return 0.0  # no final answer (round limit) = 0, as in sim_score
    prompt = f"{EVAL_PROMPT}\n\nQuestion: {question}\nGround Truth Answer: {gold}\nPredicted Answer: {pred}\n"
    try:
        r = client.beta.messages.create(
            model=JUDGE_MODEL, max_tokens=2000, messages=[{"role": "user", "content": prompt}],
            betas=["server-side-fallback-2026-07-01"], fallbacks="default", output_config={"effort": "low"})
    except anthropic.APIError:
        return 0.0
    if r.stop_reason == "refusal":
        return 0.0
    text = "".join(b.text for b in r.content if b.type == "text")
    m = re.search(r'"Score"\s*:\s*([-+]?\d*\.?\d+)', text)
    return min(1.0, max(0.0, float(m.group(1)))) if m else 0.0
