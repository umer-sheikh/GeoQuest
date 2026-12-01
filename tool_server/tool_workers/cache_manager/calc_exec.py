"""Run the official Calculator tool on a replay-cache miss.

Same code path as the official worker (online_workers/Calculator_worker.py):
  - safe_eval(expression) with the `math` module, max/min/round/sum and no builtins;
  - a 2 s timeout (worker default);
  - success -> {"text": f"{result}", "error_code": 0},
    missing argument -> error_code 2, any exception -> "Error in calculator: <e>", error_code 1.
Isolation: every call runs in its own Python subprocess (-I, address-space limit), so an
expression cannot hang, crash or change the harness process. No tool server is needed.
"""
import json
import os
import resource
import subprocess
import sys

TIMEOUT = float(os.getenv("REPLAY_CALC_TIMEOUT", "2"))
MEM_BYTES = int(float(os.getenv("REPLAY_CALC_MEM_GB", "1")) * 2**30)

# body of Calculator_worker.safe_eval, unchanged (addict.Addict replaced by an equivalent
# attribute namespace so the child needs only the standard library)
_CHILD = r'''
import json, math, sys, types
expr = sys.stdin.read()
def safe_eval(expr):
    math_methods = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
    allowed_methods = {
        "math": types.SimpleNamespace(**math_methods),
        "max": max,
        "min": min,
        "round": round,
        "sum": sum,
        **math_methods,
    }
    allowed_methods["__builtins__"] = None
    return eval(expr, allowed_methods, allowed_methods)
try:
    out = {"text": f"{safe_eval(expr)}"}
except BaseException as e:
    out = {"exc": str(e)}
sys.stdout.write("\n__CALC_RESULT__" + json.dumps(out))
'''


def _limit():
    resource.setrlimit(resource.RLIMIT_AS, (MEM_BYTES, MEM_BYTES))


def run_calculator(params):
    """Returns the worker-style response dict {"text", "error_code"}."""
    if not isinstance(params, dict) or "expression" not in params:
        return {"text": "Missing required parameter: 'expression' for calculator.", "error_code": 2}
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _CHILD], input=str(params.get("expression")),
                           capture_output=True, text=True, timeout=TIMEOUT, preexec_fn=_limit)
    except subprocess.TimeoutExpired:
        return {"text": "Error in calculator: function timed out", "error_code": 1}
    tail = p.stdout.rsplit("__CALC_RESULT__", 1)
    if len(tail) != 2:
        return {"text": f"Error in calculator: process exited ({p.returncode})", "error_code": 1}
    out = json.loads(tail[1])
    if "exc" in out:
        return {"text": f"Error in calculator: {out['exc']}", "error_code": 1}
    return {"text": out["text"], "error_code": 0}
