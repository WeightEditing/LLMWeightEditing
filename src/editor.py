"""LLM weight editor T_K (proposal Sec. 5).

Each round the editor (Claude Opus 5.5, effort=high, via the headless Claude Code CLI with
ALL tools disabled) sees: task description, architecture, feature names, every tensor value,
the feedback cross-entropy, up to 16 misclassified feedback sentences, and a summary of its
own previous rounds in this trajectory. It returns ONE numerical parameter patch. The harness
performs ONE candidate evaluation (feedback-set CE) and keeps the patch only if CE strictly
decreases. Rejected and invalid patches still consume the round. No gradients, optimizer calls,
code execution, inference-code changes, dev or test access are available to the editor.

Each trajectory is an independent context (fresh CLI process per round, no session
persistence; continuity only through the history section built from this trajectory's own log).
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from .model import SHAPES, copy_params, evaluate

EDITOR_MODEL = "claude-opus-5-5"
EDITOR_EFFORT = "high"
MAX_ABS_PARAM = 100.0
MAX_ERRORS_SHOWN = 16

SYSTEM_PROMPT = """You are a weight-space editor. You directly edit the parameters of a small \
neural-network sentiment classifier by writing numerical patches. You cannot run code, \
compute gradients, call an optimizer, or see any held-out data: you reason about the weights, \
the feature names and the observed errors, and write a patch. Respond with concise reasoning, \
then end your reply with exactly one JSON patch inside a ```json fenced block."""

# Tool-use extension (not part of the frozen protocol): same prompt, plus ONE restricted tool.
SYSTEM_PROMPT_TOOLS = """You are a weight-space editor. You directly edit the parameters of a small \
neural-network sentiment classifier by writing numerical patches. You cannot compute gradients, \
call an optimizer, or see any held-out data. You have one restricted tool, described in the \
prompt, to help with arithmetic and analysis; you reason about the weights, the feature names and \
the observed errors, and write a patch. Respond with concise reasoning, then end your reply with \
exactly one JSON patch inside a ```json fenced block."""

TOOLS_TEXT = {
    "calc": ("## Tool\nYou have one tool, `calc`, which evaluates a single arithmetic expression "
             "(numbers, + - * / ** %, parentheses, lists; exp, log, sqrt, tanh, abs, min, max, sum, round). "
             "It has no variables and cannot see the model or any data: type in the numbers you need "
             "from this prompt. Use it, for example, to compute hidden activations, logits and P(pos) "
             "of an example before and after a patch you are considering. At most 30 calls this round. "
             "Gradients and optimizer calls remain unavailable, and the harness still evaluates exactly "
             "one candidate (your final patch) on the full feedback set."),
    "calcdot": ("## Tool\nYou have one tool, `calc`, which evaluates a single arithmetic expression "
                "(numbers, + - * / ** %, parentheses, lists; exp, log, sqrt, tanh, abs, min, max, sum, round, "
                "and dot(a, b) for the dot product of two equal-length lists). "
                "It has no variables and cannot see the model or any data: type in the numbers you need "
                "from this prompt. Use it, for example, to compute hidden activations, logits and P(pos) "
                "of an example before and after a patch you are considering. At most 30 calls this round. "
                "Gradients and optimizer calls remain unavailable, and the harness still evaluates exactly "
                "one candidate (your final patch) on the full feedback set."),
    "numpy": ("## Tool\nYou have one tool, `python`, which runs a Python snippet in an isolated process "
              "where only numpy and math can be imported. Preloaded: W1, b1, W2, b2 (the current "
              "parameters, copies), `features` (the 256 names, aligned with W1 columns), and X_shown / "
              "y_shown (the misclassified feedback examples listed at the end of this prompt, same order, "
              "y = 1 for positive). No other data is available. You may use it to analyse the weights and "
              "to compute the network's outputs on the shown examples, including under a patch you are "
              "considering. NOT allowed: gradient-based optimisation, fitting, or automated search over "
              "weights (e.g. gradient descent, least squares, or loops that score many candidate patches "
              "and keep the best); the patch must be designed by you. At most 30 calls this round. The "
              "harness still evaluates exactly one candidate (your final patch) on the full 128-sentence "
              "feedback set, most of which you cannot see."),
}

PATCH_SPEC = """## Patch format
Return one JSON object:
```json
{"summary": "<one or two sentences describing the edit>",
 "ops": [ <op>, <op>, ... ]}
```
Each op is applied in order to the current parameters:
- Matrix op: {"param": "W1" | "W2", "op": "set" | "add" | "scale", "rows": R, "cols": C, "value": V}
- Vector op: {"param": "b1" | "b2", "op": "set" | "add" | "scale", "idx": I, "value": V}
R / C / I are an integer, a list of integers, or "all". For W1, "cols" may also use feature \
names (strings) instead of indices, e.g. "cols": ["great", "dull"]. W1 rows are hidden units \
0-15; W2 rows are classes (0 = negative, 1 = positive) and W2 cols are hidden units.
V is a number (broadcast to the whole selection) or a nested list whose shape matches the \
selection (len(rows) x len(cols) for matrices, len(idx) for vectors). "set" overwrites, \
"add" adds, "scale" multiplies. All resulting values must be finite with |value| <= 100.
An empty "ops" list is allowed (a no-op round)."""


# ----------------------------------------------------------------------------- patch handling
class PatchError(ValueError):
    pass


def _sel(spec, n: int, names: list[str] | None = None) -> np.ndarray:
    if isinstance(spec, str) and spec == "all":
        return np.arange(n)
    items = spec if isinstance(spec, list) else [spec]
    out = []
    for it in items:
        if isinstance(it, bool):
            raise PatchError(f"bad index {it!r}")
        if isinstance(it, (int, np.integer)) or (isinstance(it, float) and it.is_integer()):
            i = int(it)
            if not 0 <= i < n:
                raise PatchError(f"index {i} out of range [0,{n})")
            out.append(i)
        elif isinstance(it, str) and names is not None and it in names:
            out.append(names.index(it))
        else:
            raise PatchError(f"bad index {it!r}")
    if not out:
        raise PatchError("empty selection")
    return np.array(out)


def apply_patch(params: dict, patch: dict, feature_names: list[str]) -> dict:
    if not isinstance(patch, dict) or not isinstance(patch.get("ops"), list):
        raise PatchError("patch must be an object with an 'ops' list")
    p = copy_params(params)
    for k, op in enumerate(patch["ops"]):
        if not isinstance(op, dict):
            raise PatchError(f"op {k} is not an object")
        name, kind = op.get("param"), op.get("op")
        if name not in SHAPES:
            raise PatchError(f"op {k}: unknown param {name!r}")
        if kind not in ("set", "add", "scale"):
            raise PatchError(f"op {k}: unknown op {kind!r}")
        if "value" not in op:
            raise PatchError(f"op {k}: missing value")
        try:
            val = np.asarray(op["value"], dtype=np.float64)
        except (TypeError, ValueError) as e:
            raise PatchError(f"op {k}: non-numeric value") from e
        if len(SHAPES[name]) == 2:
            r = _sel(op.get("rows", "all"), SHAPES[name][0])
            c = _sel(op.get("cols", "all"), SHAPES[name][1], feature_names if name == "W1" else None)
            ix = np.ix_(r, c)
            shape = (len(r), len(c))
        else:
            ix = _sel(op.get("idx", "all"), SHAPES[name][0])
            shape = (len(ix),)
        try:
            val = np.broadcast_to(val, shape)
        except ValueError as e:
            raise PatchError(f"op {k}: value shape {val.shape} does not match selection {shape}") from e
        if not np.all(np.isfinite(val)):
            raise PatchError(f"op {k}: non-finite value")
        cur = p[name][ix].astype(np.float64)
        new = val if kind == "set" else (cur + val if kind == "add" else cur * val)
        p[name][ix] = new.astype(np.float32)
    for name, v in p.items():
        if not np.all(np.isfinite(v)) or np.abs(v).max() > MAX_ABS_PARAM:
            raise PatchError(f"{name} has non-finite or |value| > {MAX_ABS_PARAM}")
    return p


def extract_patch(text: str) -> dict:
    blocks = re.findall(r"```json\s*(.*?)```", text, flags=re.S)
    if not blocks:
        raise PatchError("no ```json block in response")
    try:
        return json.loads(blocks[-1])
    except json.JSONDecodeError as e:
        raise PatchError(f"invalid JSON: {e}") from e


def n_changed(a: dict, b: dict) -> int:
    return int(sum((a[k] != b[k]).sum() for k in a))


# ----------------------------------------------------------------------------- prompt
def _fmt(v) -> str:
    return " ".join(f"{x:.3f}" for x in np.ravel(v))


def shown_errors(params: dict, data: dict) -> np.ndarray:
    """Indices (into the feedback set) of the misclassified examples shown in the prompt."""
    fb = data["feedback_idx"]
    Xf, yf = data["X_pool"][fb], data["y_pool"][fb]
    ev = evaluate(params, Xf, yf)
    wrong = np.flatnonzero(ev["pred"] != yf)
    loss = -np.log(np.where(yf == 1, ev["p_pos"], 1 - ev["p_pos"]) + 1e-12)
    return wrong[np.argsort(-loss[wrong])][:MAX_ERRORS_SHOWN]


def build_prompt(params: dict, data: dict, round_k: int, K: int, history: list[dict],
                 mask_names: bool = False, tools: str | None = None) -> str:
    names = [f"f{i}" for i in range(256)] if mask_names else data["features"]
    fb = data["feedback_idx"]
    Xf, yf = data["X_pool"][fb], data["y_pool"][fb]
    ev = evaluate(params, Xf, yf)
    L = []
    L.append("## Task\nBinary sentiment classification of English movie-review sentences "
             "(Stanford Sentiment Treebank). Class 0 = negative, class 1 = positive. The goal is "
             "high accuracy on unseen sentences from the same distribution.")
    L.append("## Input representation\n256 TF-IDF features over lower-cased tokens (stop words "
             "removed except negations such as not / n't / no / never; unigrams plus a few bigrams; "
             "vocabulary and IDF fitted on the training pool). Each input vector is L2-normalised, so "
             "values lie in [0, 1]; a typical sentence has about 2-6 non-zero features with values "
             "around 0.3-0.8, and about 9% of sentences have no active feature at all (all-zero input)."
             + (" Feature names are hidden in this condition; features are identified only by index."
                if mask_names else ""))
    L.append("## Architecture\nh = ReLU(W1 @ x + b1) with W1 of shape [16, 256] and b1 of shape [16]; "
             "logits = W2 @ h + b2 with W2 of shape [2, 16] and b2 of shape [2]; "
             "P = softmax(logits); prediction = argmax. 4,146 parameters in total.")
    L.append(f"## Protocol\nThis is round {round_k} of {K}. Each round you submit exactly one patch. "
             "The harness applies it to the current parameters and evaluates the candidate ONCE on a "
             "fixed feedback set of 128 labelled training sentences. The patch is kept only if the "
             "mean cross-entropy on the feedback set strictly decreases; otherwise it is discarded and "
             "the parameters stay as they are. Invalid patches are discarded. Every round counts "
             "against the budget whatever the outcome. The parameters after the last round are the "
             "final classifier, which is then judged on unseen sentences.")
    L.append(PATCH_SPEC)
    if tools:
        L.append(TOOLS_TEXT[tools])
    if history:
        L.append("## Your previous rounds in this run")
        for h in history:
            L.append(f"- Round {h['round']}: {h['outcome'].upper()}. Feedback CE {h['ce_before']:.4f}"
                     + (f" -> candidate {h['ce_candidate']:.4f}" if h.get('ce_candidate') is not None else "")
                     + f". {h.get('error') or ''} Your summary: {h.get('summary') or '(none)'}")
    L.append(f"## Current state\nFeedback set: cross-entropy {ev['ce']:.4f}, accuracy "
             f"{ev['acc']:.3f} ({int(round(ev['acc'] * len(yf)))}/{len(yf)}).")
    L.append("### Parameters\n"
             f"b2 (neg, pos) = [{_fmt(params['b2'])}]\n"
             f"W2 row 0 (neg), hidden units h0..h15 = [{_fmt(params['W2'][0])}]\n"
             f"W2 row 1 (pos), hidden units h0..h15 = [{_fmt(params['W2'][1])}]\n"
             f"b1, h0..h15 = [{_fmt(params['b1'])}]\n"
             "W1, one line per input feature: `index | feature | weights into h0..h15`")
    W1 = params["W1"]
    L.append("\n".join(f"{j} | {names[j]} | {_fmt(W1[:, j])}" for j in range(W1.shape[1])))
    wrong = np.flatnonzero(ev["pred"] != yf)
    loss = -np.log(np.where(yf == 1, ev["p_pos"], 1 - ev["p_pos"]) + 1e-12)
    wrong = wrong[np.argsort(-loss[wrong])][:MAX_ERRORS_SHOWN]
    L.append(f"### Misclassified feedback sentences ({len(wrong)} shown, highest loss first)")
    for i in wrong:
        x = Xf[i]
        act = ", ".join(f"{names[j]}[{j}]={x[j]:.2f}" for j in np.flatnonzero(x))
        txt = "" if mask_names else f"\"{data['pool_text'][fb[i]]}\" | "
        L.append(f"- gold={'pos' if yf[i] else 'neg'}, P(pos)={ev['p_pos'][i]:.3f} | {txt}"
                 f"active features: {act or '(none)'}")
    if len(wrong) == 0:
        L.append("(none)")
    L.append("Write your reasoning briefly, then the JSON patch.")
    return "\n\n".join(L)


# ----------------------------------------------------------------------------- LLM call
LIMIT_RE = re.compile(r"rate.?limit|usage limit|limit reached|429|overloaded|529|quota|resets? at",
                      re.I)


def call_editor(prompt: str, max_retries: int = 5, tools: str | None = None,
                tool_log: Path | None = None, tool_state: Path | None = None) -> dict:
    """One editor call through the headless Claude Code CLI with no tools.

    Infrastructure failures (non-zero exit / no result) are retried and do NOT consume a round;
    a returned answer that has no valid patch DOES consume the round (handled by the caller).
    Usage/rate-limit errors wait (up to ~6h in total) for the limit to reset instead of failing.
    """
    cmd = ["claude", "-p", "--model", EDITOR_MODEL, "--effort", EDITOR_EFFORT,
           "--tools", "", "--strict-mcp-config", "--system-prompt", SYSTEM_PROMPT,
           "--output-format", "json", "--no-session-persistence"]
    if tools:
        import sys
        root = Path(__file__).resolve().parents[1]
        cfg = {"mcpServers": {"ed": {"type": "stdio", "command": sys.executable,
                                     "args": ["-I", str(root / "src" / "tool_server.py"), tools,
                                              str(tool_log), str(tool_state or "-"), "30"]}}}
        tname = "python" if tools == "numpy" else "calc"
        cmd[cmd.index("--system-prompt") + 1] = SYSTEM_PROMPT_TOOLS
        cmd += ["--mcp-config", json.dumps(cfg), "--allowedTools", f"mcp__ed__{tname}"]
    last, waited, attempt = None, 0.0, 0
    while attempt < max_retries:
        attempt += 1
        with tempfile.TemporaryDirectory() as cwd:  # empty cwd: no project files / CLAUDE.md
            t0 = time.time()
            try:
                r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=cwd,
                                   timeout=3600)
            except subprocess.TimeoutExpired:
                r = subprocess.CompletedProcess(cmd, -9, stdout="", stderr="timeout after 3600s")
            wall = time.time() - t0
        try:
            out = json.loads(r.stdout)
            if out.get("is_error") or "result" not in out:
                raise ValueError(out.get("result") or "no result")
            usage = out.get("usage", {})
            mu = out.get("modelUsage", {})
            return {"text": out["result"], "wall_s": wall, "attempts": attempt,
                    "stop_reason": out.get("stop_reason"),
                    "models": list(mu.keys()),
                    "usage": {"input_tokens": usage.get("input_tokens"),
                              "cache_creation_input_tokens": usage.get("cache_creation_input_tokens"),
                              "cache_read_input_tokens": usage.get("cache_read_input_tokens"),
                              "output_tokens": usage.get("output_tokens"),
                              "thinking_tokens": (usage.get("output_tokens_details") or {}).get("thinking_tokens")},
                    "cost_usd": out.get("total_cost_usd"),
                    "session_id": out.get("session_id"), "num_turns": out.get("num_turns")}
        except (json.JSONDecodeError, ValueError) as e:
            last = f"attempt {attempt}: rc={r.returncode} err={e} stdout={r.stdout[-300:]} stderr={r.stderr[-300:]}"
            if LIMIT_RE.search(r.stdout + r.stderr + str(e)) and waited < 6 * 3600:
                print(f"[editor] usage/rate limit hit, waiting 15 min ({last[:200]})", flush=True)
                time.sleep(900)
                waited += 900
                attempt -= 1  # limit waits do not count as failed attempts
            else:
                time.sleep(20 * attempt)
    raise RuntimeError(f"editor call failed after {max_retries} attempts: {last}")


# ----------------------------------------------------------------------------- Gemini backend
# Same contract as the Claude path: one stateless API call per round (the model has no file system,
# no shell and no memory beyond the prompt), the same system prompt and prompt, and the same tool
# server (src/tool_server.py, spoken to over MCP stdio exactly as the Claude CLI does), so tool
# behaviour, the 30-call budget and roundNN_toolcalls.jsonl are identical across editors.
GEMINI_MODEL = "gemini-4-neon"  # study editor; override per run (e.g. gemini-3.8-flash for cheap tests)
GEMINI_THINKING = "high"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_MAX_TURNS = 40  # model turns per round; the tool budget (30 calls) is enforced by the server


def _gemini_key() -> str:
    import os
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        env = Path(__file__).resolve().parents[1] / ".env"
        if env.exists():
            for line in env.read_text().splitlines():
                k, _, v = line.partition("=")
                if k.strip() == "GEMINI_API_KEY":
                    key = v.strip().strip('"').strip("'")
    if not key:
        raise RuntimeError("GEMINI_API_KEY not set (environment or .env)")
    return key


class _HTTPFail(Exception):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status = status


def _gemini_post(body: dict, key: str, model: str, timeout: float = 900) -> dict:
    import urllib.error
    import urllib.request
    req = urllib.request.Request(GEMINI_URL.format(model=model), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    import ssl
    # python.org builds on macOS ship without a CA store; fall back to the system bundle.
    ca = "/etc/ssl/cert.pem" if Path("/etc/ssl/cert.pem").exists() else None
    ctx = ssl.create_default_context(cafile=ca)
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise _HTTPFail(e.code, e.read().decode(errors="replace")) from None


class _MCPTools:
    """Runs src/tool_server.py as an MCP stdio subprocess (one per round, like the Claude CLI)."""

    def __init__(self, tools: str, tool_log: Path, tool_state: Path | None):
        import sys
        root = Path(__file__).resolve().parents[1]
        self.p = subprocess.Popen([sys.executable, "-I", str(root / "src" / "tool_server.py"), tools,
                                   str(tool_log), str(tool_state or "-"), "30"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.n = 0
        self._rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                 "clientInfo": {"name": "editor-harness", "version": "1.0"}})
        self.tool = self._rpc("tools/list", {})["tools"][0]

    def _rpc(self, method: str, params: dict) -> dict:
        self.n += 1
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params}) + "\n")
        self.p.stdin.flush()
        msg = json.loads(self.p.stdout.readline())
        if "error" in msg:
            raise RuntimeError(f"tool server: {msg['error']}")
        return msg["result"]

    def declaration(self) -> dict:
        return {"name": self.tool["name"], "description": self.tool["description"],
                "parameters": self.tool["inputSchema"]}

    def call(self, name: str, args: dict) -> tuple[str, bool]:
        r = self._rpc("tools/call", {"name": name, "arguments": args})
        return "".join(c.get("text", "") for c in r["content"]), bool(r.get("isError"))

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=10)


# Paid tier, Standard service, USD per 1M tokens: (input, cached input, output incl. thinking).
# Source: https://aistudio.google.com/docs/pricing, read 2026-12-13. Entries are
# (first day valid, prices); the last entry whose date has passed applies. No prompt-size tiers
# were listed for these models. NOT modelled: the cache-write surcharge on Gemini 4 models
# announced from 2027-01-12 (1.25x input); the API does not report cache writes separately.
GEMINI_PRICES = {
    "gemini-4-neon":     [("2000-01-01", (3.00, 0.15, 15.00))],
    "gemini-4-hydrogen": [("2000-01-01", (1.50, 0.075, 7.50))],
    "gemini-4-carbon":   [("2000-01-01", (4.00, 0.20, 20.00))],
    "gemini-4-argon":    [("2000-01-01", (4.00, 0.20, 20.00))],
    "gemini-3.8-flash":  [("2000-01-01", (0.75, 0.075, 3.75)), ("2027-01-01", (1.50, 0.15, 7.50))],
}


def gemini_cost_usd(model: str, usage_metadata: dict, day: str | None = None) -> float | None:
    """Cost of ONE generateContent response from its usageMetadata (None if the model is unpriced).
    promptTokenCount includes cachedContentTokenCount; output = candidates + thoughts."""
    tiers = GEMINI_PRICES.get(model)
    if not tiers:
        return None
    day = day or time.strftime("%Y-%m-%d")
    p_in, p_cache, p_out = [p for start, p in tiers if start <= day][-1]
    prompt = usage_metadata.get("promptTokenCount", 0)
    cached = usage_metadata.get("cachedContentTokenCount", 0)
    out = usage_metadata.get("candidatesTokenCount", 0) + usage_metadata.get("thoughtsTokenCount", 0)
    return ((prompt - cached) * p_in + cached * p_cache + out * p_out) / 1e6


def _gemini_round(prompt: str, key: str, model: str, thinking: str, tools: str | None, tool_log,
                  tool_state, spend: dict) -> dict:
    """One editor round: a multi-turn tool loop when tools are on, else a single request.
    spend["usd"] is incremented after every API response, so failed attempts are still counted."""
    srv = _MCPTools(tools, tool_log, tool_state) if tools else None
    body = {"systemInstruction": {"parts": [{"text": SYSTEM_PROMPT_TOOLS if tools else SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"thinkingConfig": {"thinkingLevel": thinking},
                                 "maxOutputTokens": 65536}}
    if srv:
        body["tools"] = [{"functionDeclarations": [srv.declaration()]}]
    usage = {"input_tokens": 0, "cache_creation_input_tokens": None, "cache_read_input_tokens": 0,
             "output_tokens": 0, "thinking_tokens": 0}
    models, turns, finish = set(), 0, None
    try:
        while True:
            turns += 1
            if srv and turns >= GEMINI_MAX_TURNS:  # force a final text answer
                body["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}
            out = _gemini_post(body, key, model)
            um = out.get("usageMetadata", {})
            usage["input_tokens"] += um.get("promptTokenCount", 0)
            usage["cache_read_input_tokens"] += um.get("cachedContentTokenCount", 0)
            usage["output_tokens"] += um.get("candidatesTokenCount", 0) + um.get("thoughtsTokenCount", 0)
            usage["thinking_tokens"] += um.get("thoughtsTokenCount", 0)
            c_usd = gemini_cost_usd(model, um)
            if c_usd is None:
                spend["unpriced"] = True
            else:
                spend["usd"] += c_usd
            models.add(out.get("modelVersion", model))
            cands = out.get("candidates") or []
            if not cands or "content" not in cands[0]:
                raise ValueError(f"no candidate (finish={cands[0].get('finishReason') if cands else None}, "
                                 f"feedback={out.get('promptFeedback')})")
            content, finish = cands[0]["content"], cands[0].get("finishReason")
            parts = content.get("parts", [])
            calls = [p["functionCall"] for p in parts if "functionCall" in p]
            if not calls:
                text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                if not text.strip():
                    raise ValueError(f"empty answer (finish={finish})")
                return {"text": text, "stop_reason": finish, "models": sorted(models), "usage": usage,
                        "num_turns": turns}
            body["contents"].append(content)  # echoed verbatim (keeps thoughtSignature)
            resp_parts = []
            for c in calls:
                if srv is None:
                    res, err = "no tools are available in this condition", True
                else:
                    res, err = srv.call(c.get("name", ""), c.get("args") or {})
                fr = {"name": c.get("name", ""), "response": {"error": res} if err else {"result": res}}
                if c.get("id"):
                    fr["id"] = c["id"]
                resp_parts.append({"functionResponse": fr})
            body["contents"].append({"role": "user", "parts": resp_parts})
    finally:
        if srv:
            srv.close()


def call_editor_gemini(prompt: str, max_retries: int = 5, tools: str | None = None,
                       tool_log: Path | None = None, tool_state: Path | None = None,
                       model: str = GEMINI_MODEL, thinking: str = GEMINI_THINKING) -> dict:
    """Gemini counterpart of call_editor (same return dict). A failed attempt restarts the round
    from scratch, with the tool log cleared, so the log holds only the attempt that produced the patch.
    cost_usd = money spent on the WHOLE round, failed attempts included (tokens x GEMINI_PRICES);
    usage counts only the successful attempt. cost_usd is None if the model has no price entry."""
    key = _gemini_key()
    spend = {"usd": 0.0, "unpriced": False}
    last, waited, attempt = None, 0.0, 0
    while attempt < max_retries:
        attempt += 1
        if tool_log is not None:
            Path(tool_log).unlink(missing_ok=True)
        t0 = time.time()
        try:
            r = _gemini_round(prompt, key, model, thinking, tools, tool_log, tool_state, spend)
            return {**r, "wall_s": time.time() - t0, "attempts": attempt,
                    "cost_usd": None if spend["unpriced"] else round(spend["usd"], 6),
                    "session_id": None}
        except (_HTTPFail, ValueError, OSError, json.JSONDecodeError) as e:
            last = f"attempt {attempt}: {e}"
            limited = isinstance(e, _HTTPFail) and e.status in (429, 503)
            if limited and waited < 6 * 3600:
                print(f"[editor] Gemini rate limit/overload, waiting 60 s ({last[:200]})", flush=True)
                time.sleep(60)
                waited += 60
                attempt -= 1
            else:
                time.sleep(20 * attempt)
    raise RuntimeError(f"Gemini editor call failed after {max_retries} attempts "
                       f"(${spend['usd']:.4f} spent on them): {last}")


EDITORS = {"claude": (EDITOR_MODEL, EDITOR_EFFORT), "gemini": (GEMINI_MODEL, GEMINI_THINKING)}


# ----------------------------------------------------------------------------- trajectory
def run_trajectory(p_start: dict, data: dict, K: int, outdir: Path, mask_names: bool = False,
                   log=print, tools: str | None = None, editor: str = "claude",
                   editor_model: str | None = None, editor_thinking: str | None = None) -> tuple[dict, list[dict]]:
    """T_K(p_start). Resumable: completed rounds are read back from outdir.
    editor: claude | gemini; editor_model / editor_thinking override the Gemini model and thinking
    level (defaults GEMINI_MODEL, GEMINI_THINKING; use e.g. gemini-3.8-flash + low for smoke tests)."""
    model_id = (editor_model or GEMINI_MODEL) if editor == "gemini" else EDITOR_MODEL
    effort = (editor_thinking or GEMINI_THINKING) if editor == "gemini" else EDITOR_EFFORT
    outdir.mkdir(parents=True, exist_ok=True)
    fb = data["feedback_idx"]
    Xf, yf = data["X_pool"][fb], data["y_pool"][fb]
    np.savez(outdir / "round00_params.npz", **p_start)
    params, history = copy_params(p_start), []
    for k in range(1, K + 1):
        rec_path = outdir / f"round{k:02d}.json"
        if rec_path.exists():
            rec = json.load(open(rec_path))
            params = dict(np.load(outdir / f"round{k:02d}_params.npz"))
            history.append(rec)
            continue
        ce_before = evaluate(params, Xf, yf)["ce"]
        prompt = build_prompt(params, data, k, K, history, mask_names, tools)
        (outdir / f"round{k:02d}_prompt.txt").write_text(prompt)
        tool_log = outdir / f"round{k:02d}_toolcalls.jsonl"
        tool_state = None
        if tools:
            tool_log.unlink(missing_ok=True)
            if tools == "numpy":
                sh = shown_errors(params, data)
                tool_state = outdir / f"round{k:02d}_toolstate.npz"
                np.savez(tool_state, **params, X_shown=Xf[sh], y_shown=yf[sh],
                         features=np.array(data["features"]))
        if editor == "gemini":
            resp = call_editor_gemini(prompt, tools=tools, tool_log=tool_log, tool_state=tool_state,
                                      model=model_id, thinking=effort)
        else:
            resp = call_editor(prompt, tools=tools, tool_log=tool_log, tool_state=tool_state)
        (outdir / f"round{k:02d}_response.txt").write_text(resp["text"])
        rec = {"round": k, "ce_before": ce_before, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
               "prompt_chars": len(prompt), "editor_model": model_id, "editor_effort": effort,
               **{k2: resp[k2] for k2 in ("wall_s", "attempts", "stop_reason", "models", "usage", "cost_usd")},
               "tools": tools, "num_turns": resp.get("num_turns"),
               "tool_calls": (sum(1 for _ in open(tool_log)) if tools and tool_log.exists() else 0),
               "ce_candidate": None, "summary": None, "error": None, "n_params_changed": 0}
        try:
            patch = extract_patch(resp["text"])
            rec["summary"] = str(patch.get("summary", ""))[:500] if isinstance(patch, dict) else None
            rec["n_ops"] = len(patch.get("ops", [])) if isinstance(patch, dict) else None
            cand = apply_patch(params, patch, data["features"])
            ce_c = evaluate(cand, Xf, yf)["ce"]  # the single candidate evaluation
            rec["ce_candidate"] = ce_c
            rec["n_params_changed"] = n_changed(params, cand)
            if ce_c < ce_before:
                rec["outcome"], params = "accepted", cand
            else:
                rec["outcome"] = "rejected"
            json.dump(patch, open(outdir / f"round{k:02d}_patch.json", "w"))
        except PatchError as e:
            rec["outcome"], rec["error"] = "invalid", f"Invalid patch: {e}."
        rec["ce_after"] = evaluate(params, Xf, yf)["ce"]
        np.savez(outdir / f"round{k:02d}_params.npz", **params)
        json.dump(rec, open(rec_path, "w"), indent=1)
        history.append(rec)
        log(f"[{outdir.parent.name}/{outdir.name}] round {k}/{K}: {rec['outcome']} CE {ce_before:.4f}"
            f" -> {rec['ce_after']:.4f} (changed {rec['n_params_changed']}, {resp['wall_s']:.0f}s, "
            f"${resp['cost_usd'] or 0:.2f})")
    return params, history
