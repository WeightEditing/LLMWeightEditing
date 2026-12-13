import ast, hashlib, json, math, operator, sys, time
from pathlib import Path
import numpy as np

ROOT = Path("/Users/mishazher/Projects/NLP/FinalProject")
sys.path.insert(0, str(ROOT))
from src import data
from src.model import init_params, evaluate
from src.editor import build_prompt, extract_patch, apply_patch, n_changed, PatchError

SEED, K = 100, 5
OUTDIR = ROOT / f"results/ext_tools_calc_gemini4neon/seed{SEED}/llm_from_init"

_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
}
_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "exp": math.exp, "log": math.log, "sqrt": math.sqrt, "tanh": math.tanh,
    "abs": abs, "min": min, "max": max, "sum": sum, "round": round,
}

def run_calc(expr):
    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.List):
            return [_eval(elt) for elt in node.elts]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
            return _UNARYOPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
            return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
        raise ValueError(f"Unsupported syntax: {type(node).__name__}")
    try:
        val = _eval(ast.parse(expr, mode="eval"))
        return str(val), False
    except Exception as e:
        return f"error: {e}", True

cmd = sys.argv[1]
if cmd == "init":
    d = data.load()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    p0 = init_params(SEED)
    np.savez(OUTDIR / "round00_params.npz", **p0)
    prompt = build_prompt(p0, d, 1, K, [], mask_names=False, tools="calc")
    pfile = OUTDIR / "round01_prompt.txt"
    pfile.write_text(prompt)
    print(f"Initialized seed={SEED}, K={K}. Read {pfile}")

elif cmd == "calc":
    k, expr = int(sys.argv[2]), sys.argv[3]
    tlog = OUTDIR / f"round{k:02d}_toolcalls.jsonl"
    n = sum(1 for _ in open(tlog)) if tlog.exists() else 0
    if n >= 30:
        print("error: tool budget exhausted (30 calls this round); write your patch now.")
        sys.exit(1)
    text, err = run_calc(expr)
    with open(tlog, "a") as f:
        f.write(json.dumps({"call": n + 1, "t": time.time(), "args": {"expression": expr},
                            "is_error": err, "output": text}) + "\n")
    print(text)
    sys.exit(1 if err else 0)

elif cmd == "submit":
    k, rfile = int(sys.argv[2]), Path(sys.argv[3])
    d = data.load()
    fb = d["feedback_idx"]
    Xf, yf = d["X_pool"][fb], d["y_pool"][fb]
    params = dict(np.load(OUTDIR / f"round{k-1:02d}_params.npz"))
    history = [json.load(open(OUTDIR / f"round{i:02d}.json")) for i in range(1, k)]
    ce_before = evaluate(params, Xf, yf)["ce"]
    resp_text = rfile.read_text()
    (OUTDIR / f"round{k:02d}_response.txt").write_text(resp_text)
    tlog = OUTDIR / f"round{k:02d}_toolcalls.jsonl"
    prompt_text = (OUTDIR / f"round{k:02d}_prompt.txt").read_text()
    rec = {
        "round": k, "ce_before": ce_before,
        "prompt_sha256": hashlib.sha256(prompt_text.encode()).hexdigest(),
        "prompt_chars": len(prompt_text), "editor_model": "gemini-4-neon",
        "tools": "calc",
        "tool_calls": sum(1 for _ in open(tlog)) if tlog.exists() else 0,
        "ce_candidate": None, "summary": None, "error": None, "n_params_changed": 0,
    }
    try:
        patch = extract_patch(resp_text)
        rec["summary"] = str(patch.get("summary", ""))[:500] if isinstance(patch, dict) else None
        rec["n_ops"] = len(patch.get("ops", [])) if isinstance(patch, dict) else None
        cand = apply_patch(params, patch, d["features"])
        ce_c = evaluate(cand, Xf, yf)["ce"]
        rec["ce_candidate"] = ce_c
        rec["n_params_changed"] = n_changed(params, cand)
        if ce_c < ce_before:
            rec["outcome"], params = "accepted", cand
        else:
            rec["outcome"] = "rejected"
        json.dump(patch, open(OUTDIR / f"round{k:02d}_patch.json", "w"))
    except PatchError as e:
        rec["outcome"], rec["error"] = "invalid", f"Invalid patch: {e}."
    rec["ce_after"] = evaluate(params, Xf, yf)["ce"]
    np.savez(OUTDIR / f"round{k:02d}_params.npz", **params)
    json.dump(rec, open(OUTDIR / f"round{k:02d}.json", "w"), indent=1)
    print(f"Round {k}/{K}: {rec['outcome'].upper()} | CE {ce_before:.4f} -> {rec['ce_after']:.4f} | changed {rec['n_params_changed']}")
    if k < K:
        history.append(rec)
        nxt = OUTDIR / f"round{k+1:02d}_prompt.txt"
        nxt.write_text(build_prompt(params, d, k + 1, K, history, mask_names=False, tools="calc"))
        print(f"Next prompt ready: {nxt}")

elif cmd == "eval":
    d = data.load()
    fb = d["feedback_idx"]
    p_fin = dict(np.load(OUTDIR / f"round{K:02d}_params.npz"))
    for name, X, y in [("feedback", d["X_pool"][fb], d["y_pool"][fb]), ("dev", d["X_dev"], d["y_dev"])]:
        ev = evaluate(p_fin, X, y)
        print(f"Gemini 4 Neon ({name}): acc={ev['acc']:.4f}, f1={ev['f1']:.4f}, ce={ev['ce']:.4f}")
