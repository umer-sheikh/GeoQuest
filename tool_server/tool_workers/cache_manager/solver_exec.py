"""Exp-7: execute Solver code instead of answering it from the replay cache.

Same semantics as the official worker (online_workers/Solver_worker.py):
  - strip ```python / ``` fences and a leading "python";
  - run the code in a fresh namespace pre-loaded with `from sympy import symbols, Eq, solve`;
  - return str(solution()); a None result is error_code 4, an exception error_code 1
    ("Error in Solver: <e>"), as the worker does.
Isolation: every call runs in its own Python subprocess (same interpreter, -I, no network
access needed) with a wall-clock timeout (worker default 20 s) and a memory limit, so model
code cannot hang, crash or change the harness process.
"""
import json
import os
import resource
import subprocess
import sys

TIMEOUT = float(os.getenv("REPLAY_SOLVER_TIMEOUT", "20"))
MEM_BYTES = int(float(os.getenv("REPLAY_SOLVER_MEM_GB", "2")) * 2**30)

_CHILD = r'''
import json, sys
code = sys.stdin.read()
g = {}
exec("from sympy import symbols, Eq, solve", g, g)
try:
    exec(code, g, g)
    r = eval("solution()", g, g)
    out = {"ok": r is not None, "text": None if r is None else str(r)}
except BaseException as e:
    out = {"ok": False, "exc": str(e)}
sys.stdout.write("\n__SOLVER_RESULT__" + json.dumps(out))
'''


def strip_fences(code):
    """Exactly the worker's fence handling."""
    if code.startswith("```python") and code.endswith("```"):
        code = code.split("```python")[1].split("```")[0]
    elif code.startswith("```") and code.endswith("```"):
        code = code.split("```")[1].split("```")[0]
    if code.startswith("python"):
        code = code.split("python")[1]
    return code


def _limit():
    resource.setrlimit(resource.RLIMIT_AS, (MEM_BYTES, MEM_BYTES))


def run_solver(params):
    """Returns the worker-style response dict {"text", "error_code"}."""
    if not isinstance(params, dict) or "command" not in params:
        return {"text": "Missing required parameter: command", "error_code": 2}
    try:
        code = strip_fences(str(params.get("command")))
    except Exception as e:  # the worker catches fence errors the same way
        return {"text": f"Error in Solver: {e}", "error_code": 1}
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _CHILD], input=code, capture_output=True,
                           text=True, timeout=TIMEOUT, preexec_fn=_limit)
    except subprocess.TimeoutExpired:
        return {"text": "Error in Solver: function timed out", "error_code": 1}
    tail = p.stdout.rsplit("__SOLVER_RESULT__", 1)
    if len(tail) != 2:
        return {"text": f"Error in Solver: process exited ({p.returncode})", "error_code": 1}
    out = json.loads(tail[1])
    if "exc" in out:
        return {"text": f"Error in Solver: {out['exc']}", "error_code": 1}
    if not out["ok"]:
        return {"text": "Execution returned None", "error_code": 4}
    return {"text": out["text"], "error_code": 0}
