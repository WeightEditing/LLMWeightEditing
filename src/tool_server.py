"""Minimal MCP stdio server giving the editor ONE restricted tool (tool-use extension).

Modes (argv[1]):
  calcdot-> tool `calc` as below plus dot(a, b) for two equal-length lists.
  calc   -> tool `calc`:   evaluate one arithmetic expression (numbers, + - * / ** %, parentheses,
                           exp/log/sqrt/tanh/abs/min/max/sum/round, lists). No data preloaded.
  numpy  -> tool `python`: run a Python snippet in a fresh, isolated subprocess (python -I, empty
                           working directory, 20 s limit) where only `numpy` and `math` can be
                           imported. Preloaded: the current parameters W1, b1, W2, b2 (float64
                           copies), `features` (256 names) and the misclassified feedback examples
                           SHOWN in the prompt (X_shown [n,256], y_shown [n]). Nothing else: no
                           other training data, no dev/test data, no harness code.

The server is started fresh by the CLI for every editor call (= one round), so the per-round call
budget is enforced here. Every call and result is appended to a JSONL log for auditing.

usage: python -m src.tool_server calc|numpy <log.jsonl> [<state.npz>] [<max_calls>]
"""
from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
import tempfile
import time

MODE = sys.argv[1]
LOG = sys.argv[2]
STATE = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None
MAX_CALLS = int(sys.argv[4]) if len(sys.argv) > 4 else 30
MAX_OUT = 6000
calls = 0

# ----------------------------------------------------------------------------- calculator
_FUNCS = {"exp": math.exp, "log": math.log, "sqrt": math.sqrt, "tanh": math.tanh, "abs": abs,
          "min": min, "max": max, "sum": sum, "round": round}
def _dot(a, b):
    if not (isinstance(a, list) and isinstance(b, list)) or len(a) != len(b):
        raise ValueError("dot(a, b) needs two lists of equal length")
    return sum(x * y for x, y in zip(a, b))


if MODE == "calcdot":
    _FUNCS["dot"] = _dot

_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a ** b, ast.Mod: lambda a, b: a % b}


def _ev(n):
    if isinstance(n, ast.Expression):
        return _ev(n.body)
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
        a, b = _ev(n.left), _ev(n.right)
        if isinstance(n.op, ast.Pow) and abs(b) > 100:
            raise ValueError("exponent too large")
        return _BIN[type(n.op)](a, b)
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        v = _ev(n.operand)
        return -v if isinstance(n.op, ast.USub) else v
    if isinstance(n, (ast.List, ast.Tuple)):
        return [_ev(e) for e in n.elts]
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
        return _FUNCS[n.func.id](*[_ev(a) for a in n.args])
    raise ValueError(f"unsupported syntax: {ast.dump(n)[:80]}")


def run_calc(expr: str) -> tuple[str, bool]:
    if len(expr) > 4000:
        return "error: expression longer than 4000 characters", True
    try:
        return repr(_ev(ast.parse(expr, mode="eval"))), False
    except Exception as e:  # noqa: BLE001
        return f"error: {e}", True


# ----------------------------------------------------------------------------- numpy sandbox
ALLOWED = {"numpy", "math"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "getattr", "setattr",
                "delattr", "globals", "locals", "vars", "breakpoint", "memoryview", "help", "exit",
                "quit", "importlib", "sys", "os", "subprocess", "builtins", "__builtins__"}
BANNED_ATTRS = {"load", "save", "savez", "savez_compressed", "fromfile", "tofile", "memmap",
                "loadtxt", "savetxt", "genfromtxt", "fromregex", "DataSource", "ctypeslib",
                "lib", "testing", "f2py", "distutils"}

PRELUDE = """
import numpy as np, math, builtins, sys
_d = np.load({state!r}, allow_pickle=False)
for _k in _d.files:
    if _k in ('X_shown', 'y_shown', 'M_shown', 'features'):
        continue
    globals()[_k] = _d[_k].astype(np.float64)
X_shown = _d['X_shown'].astype(np.int64 if np.issubdtype(_d['X_shown'].dtype, np.integer) else np.float64)
y_shown = _d['y_shown'].astype(np.int64)
if 'M_shown' in _d:
    M_shown = _d['M_shown'].astype(bool)
features = [str(s) for s in _d['features']]
del _d, _k
_real_import = builtins.__import__
def _guard(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name.split('.')[0] not in ('numpy', 'math') and name not in sys.modules:
        raise ImportError('only numpy and math may be imported')
    return _real_import(name, globals, locals, fromlist, level)
builtins.__import__ = _guard
for _n in ('open', 'exec', 'eval', 'compile', 'input', 'breakpoint'):
    if hasattr(builtins, _n):
        delattr(builtins, _n)
del _n
"""


def check_code(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e}"
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[0] not in ALLOWED:
                    return f"import of {a.name!r} not allowed (only numpy, math)"
        if isinstance(n, ast.ImportFrom):
            if (n.module or "").split(".")[0] not in ALLOWED or n.level:
                return f"import from {n.module!r} not allowed (only numpy, math)"
        if isinstance(n, ast.Name) and n.id in BANNED_NAMES:
            return f"name {n.id!r} not allowed"
        if isinstance(n, ast.Attribute) and (n.attr in BANNED_ATTRS or n.attr.startswith("__")):
            return f"attribute {n.attr!r} not allowed"
    return None


def run_python(code: str) -> tuple[str, bool]:
    if len(code) > 20000:
        return "error: code longer than 20000 characters", True
    bad = check_code(code)
    if bad:
        return f"rejected by sandbox: {bad}", True
    with tempfile.TemporaryDirectory() as cwd:
        script = PRELUDE.format(state=STATE) + "\n" + code
        try:
            r = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True,
                               cwd=cwd, timeout=20)
            out = r.stdout + (("\n[stderr]\n" + r.stderr[-2000:]) if r.stderr else "")
            err = r.returncode != 0
        except subprocess.TimeoutExpired:
            out, err = "error: time limit (20 s) exceeded", True
    if len(out) > MAX_OUT:
        out = out[:MAX_OUT] + f"\n... [truncated, {len(out)} chars total]"
    return out or "(no output; use print)", err


# ----------------------------------------------------------------------------- MCP plumbing
if MODE in ("calc", "calcdot"):
    TOOL = {"name": "calc",
            "description": ("Evaluate ONE arithmetic expression and return its value. Supports numbers, "
                            "+ - * / ** %, parentheses, lists, and exp, log, sqrt, tanh, abs, min, max, "
                            "sum, round" + (", dot(a, b) (dot product of two equal-length lists)"
                                            if MODE == "calcdot" else "") + ". No variables: type the numbers you need (e.g. weights from the "
                            f"prompt). At most {MAX_CALLS} calls this round."),
            "inputSchema": {"type": "object", "properties": {"expression": {"type": "string"}},
                            "required": ["expression"]}}
else:
    TOOL = {"name": "python",
            "description": ("Run a Python snippet in a fresh isolated process (state does NOT persist "
                            "between calls; 20 s limit; print what you need). Only `numpy` and `math` "
                            "can be imported (numpy is preloaded as np). Preloaded variables: W1 [16,256], "
                            "b1 [16], W2 [2,16], b2 [2] = the CURRENT parameters (float64 copies; changing "
                            "them here does not change the model), features (list of the 256 feature "
                            "names, index-aligned with W1 columns), X_shown [n,256] and y_shown [n] = the "
                            "misclassified feedback examples shown in the prompt (same order). No other "
                            f"data is available. At most {MAX_CALLS} calls this round."),
            "inputSchema": {"type": "object", "properties": {"code": {"type": "string"}},
                            "required": ["code"]}}


def send(msg):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def handle(req):
    global calls
    m, rid = req.get("method"), req.get("id")
    if rid is None:  # notification
        return
    if m == "initialize":
        pv = (req.get("params") or {}).get("protocolVersion", "2025-06-18")
        send({"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": pv, "capabilities": {"tools": {}},
            "serverInfo": {"name": "editor-tools", "version": "1.0"}}})
    elif m == "tools/list":
        send({"jsonrpc": "2.0", "id": rid, "result": {"tools": [TOOL]}})
    elif m == "tools/call":
        p = req.get("params") or {}
        args = p.get("arguments") or {}
        calls += 1
        t0 = time.time()
        if p.get("name") != TOOL["name"]:
            text, err = f"unknown tool {p.get('name')!r}", True
        elif calls > MAX_CALLS:
            text, err = (f"tool budget exhausted ({MAX_CALLS} calls this round); write your patch now."), True
        elif MODE in ("calc", "calcdot"):
            text, err = run_calc(str(args.get("expression", "")))
        else:
            text, err = run_python(str(args.get("code", "")))
        with open(LOG, "a") as f:
            f.write(json.dumps({"call": calls, "t": t0, "dt": time.time() - t0, "args": args,
                                "is_error": err, "output": text[:MAX_OUT]}) + "\n")
        send({"jsonrpc": "2.0", "id": rid,
              "result": {"content": [{"type": "text", "text": text}], "isError": err}})
    elif m == "ping":
        send({"jsonrpc": "2.0", "id": rid, "result": {}})
    else:
        send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"unknown method {m}"}})


for line in sys.stdin:
    line = line.strip()
    if line:
        try:
            handle(json.loads(line))
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(f"tool_server error: {e!r}\n")
