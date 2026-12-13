"""Trajectory, alignment, sparsity/rank, lexicon-survival, four-axis budget, and McNemar analysis.

Works on results/main/ ($0, deterministic AdamW replay from saved checkpoints) and auto-discovers
completed Option B (ext_scale_*) and Option C (pilot_*, ext_tools_numpy_*) folders via --all.

Outputs (JSON, tables.md, PNG figures) are written to results/ext_trajectories/ (or --outdir).

Usage:
    .venv/bin/python scripts/analyze_trajectories.py                  # defaults to results/main
    .venv/bin/python scripts/analyze_trajectories.py --all            # all completed study/ext dirs
    .venv/bin/python scripts/analyze_trajectories.py --targets results/main results/pilot
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402
from src.attn_model import AttnClassifier, build_vocab, encode as attn_encode  # noqa: E402
from src.editor import gemini_cost_usd  # noqa: E402
from src.model import ARCH_HPARAMS, evaluate as mlp_evaluate, train_adamw as mlp_train_adamw  # noqa: E402

PROTOCOL = json.load(open(ROOT / "protocol.json"))
ADAMW_SNAPS = [0, 1, 5, 10, 25, 50, 100, 200, 300, 400, 600, 1000]
ISO_ROUNDS = [1, 2, 3]
ISO_COSTS_USD = [0.50, 1.00]
EARLY_STOP_STEPS = list(range(0, 5001, 50)) + list(range(5500, 50001, 500))

BLUE, ORANGE, AQUA, YELLOW, PURPLE = "#257de0", "#f47230", "#00b894", "#f2a600", "#7c5cbf"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.size": 9.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
})


# --------------------------------------------------------------------------- folder discovery
def discover_targets(include_all: bool, explicit: list[str] | None) -> list[Path]:
    """Resolve target result directories cleanly without crashing on missing folders."""
    if explicit:
        out = []
        for t in explicit:
            p = Path(t)
            if not p.is_absolute():
                p = ROOT / t if (ROOT / t).exists() else ROOT / "results" / t
            if p.exists() and p.is_dir():
                out.append(p)
            else:
                print(f"[warn] target not found, skipping: {t}", file=sys.stderr)
        return out
    if not include_all:
        p = ROOT / "results" / "main"
        return [p] if p.exists() else []
    res_dir = ROOT / "results"
    candidates: list[Path] = []
    for name in ("main", "pilot", "ext_tools_calc", "ext_tools_calcdot", "ext_tools_numpy"):
        p = res_dir / name
        if p.exists() and p.is_dir():
            candidates.append(p)
    for pat in ("ext_scale_*", "pilot_*", "ext_tools_numpy_*"):
        for p in sorted(res_dir.glob(pat)):
            if p.is_dir() and p not in candidates:
                candidates.append(p)
    return candidates


def _completed_rounds(traj_dir: Path) -> int:
    if not traj_dir.is_dir():
        return 0
    k = 0
    while (traj_dir / f"round{k + 1:02d}.json").exists() and (traj_dir / f"round{k + 1:02d}_params.npz").exists():
        k += 1
    return k


def discover_seeds(folder: Path) -> list[tuple[int, Path, int, int]]:
    """Return list of (seed, seed_dir, K_init, K_post) for complete seeds in folder."""
    seed_dirs = []
    for p in folder.iterdir():
        m = re.fullmatch(r"seed(\d+)", p.name)
        if p.is_dir() and m:
            seed_dirs.append((int(m.group(1)), p))
    seed_dirs.sort(key=lambda x: x[0])
    out = []
    for s, sd in seed_dirs:
        if not (sd / "theta0.npz").exists() or not (sd / "num_only.npz").exists():
            print(f"[warn] skipping {sd}: missing theta0.npz or num_only.npz", file=sys.stderr)
            continue
        k_init = _completed_rounds(sd / "llm_from_init")
        k_post = _completed_rounds(sd / "llm_after_num")
        if k_init == 0 or k_post == 0:
            print(f"[warn] skipping {sd}: incomplete trajectories (K_init={k_init}, K_post={k_post})",
                  file=sys.stderr)
            continue
        out.append((s, sd, k_init, k_post))
    return out


# --------------------------------------------------------------------------- architecture helpers
def detect_arch(folder: Path, params: dict) -> str:
    cfg_path = folder / "config.json"
    if cfg_path.exists():
        cfg = json.load(open(cfg_path))
        if cfg.get("arch"):
            return str(cfg["arch"])
    if "E" in params:
        return "attn640"
    if "W3" in params:
        return "deepmlp"
    if "W1" in params and "W2" in params:
        return "mlp"
    return "logreg"


def load_adamw_hparams(folder: Path, arch: str) -> dict:
    """Resolve (G, lr, wd, batch_size) from folder config/sweep if present, else per-arch defaults."""
    base = ARCH_HPARAMS.get(arch, {})
    hp = {"G": int(base.get("G", PROTOCOL["G"])),
          "lr": float(base.get("lr", PROTOCOL["lr"])),
          "wd": float(base.get("wd", PROTOCOL["wd"])),
          "batch_size": int(base.get("batch_size", PROTOCOL["batch_size"]))}
    for name in ("config.json", "meta.json"):
        p = folder / name
        if p.exists():
            d = json.load(open(p))
            for k in hp:
                if k in d and d[k] is not None:
                    hp[k] = type(hp[k])(d[k])
            return hp
    sweep = folder / "adamw_sweep.json"
    if sweep.exists():
        sw = json.load(open(sweep))
        best = sw.get("best") or sw.get("chosen") or {}
        for k in ("lr", "wd", "G", "batch_size"):
            if k in best and best[k] is not None:
                hp[k] = type(hp[k])(best[k])
    return hp


def _param_keys(params: dict) -> list[str]:
    pref = ["W1", "b1", "W2", "b2", "W3", "b3", "E", "P", "pos_emb", "Wq", "W_Q", "Wk", "W_K",
            "Wv", "W_V", "out_w", "out_b"]
    ordered = [k for k in pref if k in params]
    rest = sorted(k for k in params if k not in ordered)
    return ordered + rest


def _flat_params(params: dict, keys: list[str] | None = None) -> np.ndarray:
    ks = keys if keys is not None else _param_keys(params)
    return np.concatenate([np.asarray(params[k], dtype=np.float64).ravel() for k in ks])


class _DynamicNet(nn.Module):
    """Unified PyTorch wrapper for logreg, mlp, deepmlp, and attn640."""

    def __init__(self, arch: str, params: dict):
        super().__init__()
        self.arch = arch
        self.key_map: dict[str, nn.Parameter] = {}
        if arch == "attn640":
            V, D = params["E"].shape
            L_MAX = params["P"].shape[0] if "P" in params else params["pos_emb"].shape[0]
            m = AttnClassifier(V, use_attention=any(k in params for k in ("Wq", "W_Q")), d=D)
            self.attn = m
            p_key = "P" if "P" in params else "pos_emb"
            q_key = "Wq" if "Wq" in params else "W_Q"
            k_key = "Wk" if "Wk" in params else "W_K"
            v_key = "Wv" if "Wv" in params else "W_V"
            w2_key = "W2" if "W2" in params else "out_w"
            b2_key = "b2" if "b2" in params else "out_b"
            with torch.no_grad():
                m.E.copy_(torch.from_numpy(np.asarray(params["E"], np.float32)))
                m.P.copy_(torch.from_numpy(np.asarray(params[p_key], np.float32)[:L_MAX]))
                if hasattr(m, "Wq") and q_key in params:
                    m.Wq.weight.copy_(torch.from_numpy(np.asarray(params[q_key], np.float32)))
                    m.Wk.weight.copy_(torch.from_numpy(np.asarray(params[k_key], np.float32)))
                    m.Wv.weight.copy_(torch.from_numpy(np.asarray(params[v_key], np.float32)))
                m.b1.copy_(torch.from_numpy(np.asarray(params["b1"], np.float32)))
                m.out.weight.copy_(torch.from_numpy(np.asarray(params[w2_key], np.float32)))
                m.out.bias.copy_(torch.from_numpy(np.asarray(params[b2_key], np.float32)))
            self.key_map = {"E": m.E, p_key: m.P, "b1": m.b1, w2_key: m.out.weight, b2_key: m.out.bias}
            if hasattr(m, "Wq") and q_key in params:
                self.key_map.update({q_key: m.Wq.weight, k_key: m.Wk.weight, v_key: m.Wv.weight})
        else:
            layers = []
            w_keys = sorted([k for k in params if re.fullmatch(r"W\d*", k)],
                            key=lambda s: int(s[1:] or 1))
            for i, wk in enumerate(w_keys):
                bk = "b" + wk[1:]
                out_f, in_f = params[wk].shape
                lin = nn.Linear(in_f, out_f)
                with torch.no_grad():
                    lin.weight.copy_(torch.from_numpy(np.asarray(params[wk], np.float32)))
                    lin.bias.copy_(torch.from_numpy(np.asarray(params[bk], np.float32)))
                layers.append(lin)
                self.key_map[wk] = lin.weight
                self.key_map[bk] = lin.bias
            self.layers = nn.ModuleList(layers)

    def forward(self, X, M=None):
        if self.arch == "attn640":
            return self.attn(X, M)
        h = X
        for i, lin in enumerate(self.layers):
            h = lin(h)
            if i < len(self.layers) - 1:
                h = F.relu(h)
        return h

    def export(self, template: dict) -> dict:
        return {k: self.key_map[k].detach().numpy().copy() for k in template}


def eval_split(arch: str, params: dict, X, y, M=None) -> dict:
    if arch == "mlp":
        return mlp_evaluate(params, X, y)
    net = _DynamicNet(arch, params)
    net.eval()
    with torch.no_grad():
        if arch == "attn640":
            z = net(torch.from_numpy(X), torch.from_numpy(M)).numpy().astype(np.float64)
        else:
            z = net(torch.from_numpy(X)).numpy().astype(np.float64)
    z = z - z.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    pred = logp.argmax(1)
    return {
        "acc": float((pred == y).mean()),
        "ce": float(-logp[np.arange(len(y)), y].mean()),
        "pred": pred,
        "p_pos": np.exp(logp[:, 1]),
    }


def neg_grad(arch: str, params: dict, X, y, M=None) -> dict:
    """Exact -grad L(params) on (X, y) returned as {param_name: np.ndarray}."""
    net = _DynamicNet(arch, params)
    net.zero_grad()
    if arch == "attn640":
        logits = net(torch.from_numpy(X), torch.from_numpy(M))
    else:
        logits = net(torch.from_numpy(X))
    loss = F.cross_entropy(logits, torch.from_numpy(y.astype(np.int64)))
    loss.backward()
    return {k: -p.grad.detach().numpy().astype(np.float64).copy() for k, p in net.key_map.items()}


def replay_adamw(arch: str, p0: dict, X, y, G: int, lr: float, wd: float, seed: int,
                 batch_size: int = 64, eval_fn=None, eval_steps=(),
                 time_budget_s: float | None = None, M=None) -> tuple[dict, dict]:
    """Deterministic AdamW replay matching src/model.py & src/attn_model.py seeding (10000+seed)."""
    if arch == "mlp" and M is None:
        return mlp_train_adamw(p0, X, y, G, lr, wd, seed, batch_size=batch_size,
                               eval_fn=eval_fn, eval_steps=eval_steps, time_budget_s=time_budget_s)
    import time
    net = _DynamicNet(arch, p0)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.from_numpy(X)
    Mt = torch.from_numpy(M) if M is not None else None
    yt = torch.from_numpy(y.astype(np.int64))
    g = torch.Generator().manual_seed(10_000 + seed)
    n = len(y)
    perm, pos = torch.randperm(n, generator=g), 0
    curve, eval_set = [], set(eval_steps)
    if eval_fn is not None and 0 in eval_set:
        curve.append((0, eval_fn(net.export(p0))))
    t0, steps = time.perf_counter(), 0
    for step in range(1, G + 1):
        if pos + batch_size > n:
            perm, pos = torch.randperm(n, generator=g), 0
        idx = perm[pos:pos + batch_size]
        pos += batch_size
        logits = net(Xt[idx], Mt[idx]) if Mt is not None else net(Xt[idx])
        loss = F.cross_entropy(logits, yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        steps = step
        if eval_fn is not None and step in eval_set:
            curve.append((step, eval_fn(net.export(p0))))
        if time_budget_s is not None and time.perf_counter() - t0 >= time_budget_s:
            break
    return net.export(p0), {
        "steps": steps, "backward_steps": steps, "forward_examples": steps * batch_size,
        "wall_s": time.perf_counter() - t0, "curve": curve,
    }


# --------------------------------------------------------------------------- metrics math
def cosine_sim(u: np.ndarray, v: np.ndarray) -> float | None:
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return None
    return float(np.dot(u, v) / (nu * nv))


def effective_rank(mat: np.ndarray) -> float | None:
    """exp(H(p_i)) where p_i = sigma_i^2 / sum_j sigma_j^2."""
    m = np.asarray(mat, dtype=np.float64)
    if np.linalg.norm(m) < 1e-12:
        return None
    s = np.linalg.svd(m, compute_uv=False)
    s2 = s * s
    tot = float(s2.sum())
    if tot <= 1e-24:
        return None
    p = s2 / tot
    p = p[p > 1e-18]
    ent = float(-np.sum(p * np.log(p)))
    return float(math.exp(ent))


def delta_stats(arch: str, a: dict, b: dict) -> dict:
    """Magnitude, sparsity, and effective rank of delta = b - a."""
    keys = _param_keys(a)
    da = _flat_params(a, keys)
    db = _flat_params(b, keys)
    diff = db - da
    primary_key = "E" if arch == "attn640" else ("W1" if "W1" in a else keys[0])
    dmat = np.asarray(b[primary_key], np.float64) - np.asarray(a[primary_key], np.float64)
    return {
        "l2_norm": float(np.linalg.norm(diff)),
        "frac_changed": float((np.abs(diff) > 1e-6).mean()),
        "n_changed": int((np.abs(diff) > 1e-6).sum()),
        "n_params": int(diff.size),
        "primary_matrix": primary_key,
        "eff_rank": effective_rank(dmat),
    }


def unit_vectors(arch: str, p: dict) -> np.ndarray:
    """Matrix of per-unit vectors [n_units, unit_dim]."""
    if arch == "attn640":
        return np.asarray(p["E"], np.float64).T  # [D, V]: one vector per embedding dim
    w_key = "W1" if "W1" in p else _param_keys(p)[0]
    return np.asarray(p[w_key], np.float64)  # [H, D_in]: one vector per hidden unit


def unit_norms_summary(arch: str, p: dict, top2_idx: np.ndarray | None = None) -> dict:
    U = unit_vectors(arch, p)
    norms = np.linalg.norm(U, axis=1)
    idx = top2_idx if top2_idx is not None else np.argsort(-norms)[:min(2, len(norms))]
    mask = np.ones(len(norms), dtype=bool)
    mask[idx] = False
    return {
        "norms": [float(x) for x in norms],
        "top2_idx": [int(i) for i in idx],
        "top2_mean": float(norms[idx].mean()),
        "rest_mean": float(norms[mask].mean()) if mask.any() else None,
    }


def lexicon_survival(arch: str, p_llm: dict, p_after: dict) -> dict:
    """Cosine similarity and norm ratio per unit between T_K(theta0) and N_G(T_K(theta0))."""
    U0 = unit_vectors(arch, p_llm)
    U1 = unit_vectors(arch, p_after)
    n0 = np.linalg.norm(U0, axis=1)
    n1 = np.linalg.norm(U1, axis=1)
    top2 = np.argsort(-n0)[:min(2, len(n0))]
    mask = np.ones(len(n0), dtype=bool)
    mask[top2] = False
    cos_all = [cosine_sim(U0[i], U1[i]) for i in range(len(n0))]
    ratio_all = [float(n1[i] / n0[i]) if n0[i] > 1e-12 else None for i in range(len(n0))]
    top2_cos = [cos_all[i] for i in top2 if cos_all[i] is not None]
    rest_cos = [cos_all[i] for i in np.flatnonzero(mask) if cos_all[i] is not None]
    top2_rat = [ratio_all[i] for i in top2 if ratio_all[i] is not None]
    rest_rat = [ratio_all[i] for i in np.flatnonzero(mask) if ratio_all[i] is not None]
    out = {
        "top2_units": [int(i) for i in top2],
        "per_unit_cos": cos_all,
        "per_unit_norm_before": [float(x) for x in n0],
        "per_unit_norm_after": [float(x) for x in n1],
        "top2_cos_mean": float(np.mean(top2_cos)) if top2_cos else None,
        "rest_cos_mean": float(np.mean(rest_cos)) if rest_cos else None,
        "top2_norm_ratio": float(np.mean(top2_rat)) if top2_rat else None,
        "rest_norm_ratio": float(np.mean(rest_rat)) if rest_rat else None,
    }
    if "W2" in p_llm and "W2" in p_after and arch != "attn640":
        w2_0 = np.asarray(p_llm["W2"], np.float64)
        w2_1 = np.asarray(p_after["W2"], np.float64)
        w2_cos = [cosine_sim(w2_0[:, i], w2_1[:, i]) for i in range(w2_0.shape[1])]
        t2_w2 = [w2_cos[i] for i in top2 if w2_cos[i] is not None]
        re_w2 = [w2_cos[i] for i in np.flatnonzero(mask) if w2_cos[i] is not None]
        out["w2_top2_cos_mean"] = float(np.mean(t2_w2)) if t2_w2 else None
        out["w2_rest_cos_mean"] = float(np.mean(re_w2)) if re_w2 else None
    return out


def estimate_sandbox_forward_examples(tool_log: Path, n_shown: int) -> tuple[int, int]:
    """Parse roundNN_toolcalls.jsonl to estimate private numpy sandbox forward-example equivalents.

    Returns (sandbox_fwd_examples, n_tool_calls).
    """
    if not tool_log.exists():
        return 0, 0
    fwd_examples = 0
    n_calls = 0
    for line in open(tool_log):
        line = line.strip()
        if not line:
            continue
        n_calls += 1
        rec = json.loads(line)
        if rec.get("is_error") and "rejected by sandbox" in rec.get("output", ""):
            continue
        code = (rec.get("args") or {}).get("code", "")
        if not code:
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError:
            if "X_shown" in code and not rec.get("is_error"):
                fwd_examples += n_shown
            continue
        # Functions that evaluate on X_shown or take X as argument and perform matmul/activation
        x_shown_funcs: set[str] = set()
        generic_fwd_funcs: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                src = ast.get_source_segment(code, node) or ""
                has_op = any(tok in src for tok in ("@", "matmul", "dot(", "maximum", "W1", "W"))
                if "X_shown" in src and has_op:
                    x_shown_funcs.add(node.name)
                elif has_op:
                    generic_fwd_funcs.add(node.name)
        calls_to_eval = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in x_shown_funcs:
                    calls_to_eval += 1
                elif node.func.id in generic_fwd_funcs:
                    call_src = ast.get_source_segment(code, node) or ""
                    if "X_shown" in call_src:
                        calls_to_eval += 1
        # Direct top-level matrix ops using X_shown outside helper function defs
        if calls_to_eval == 0 and "X_shown" in code and not rec.get("is_error"):
            # Count distinct X_shown matmul/loop usages
            direct = len(re.findall(r"X_shown\s*@|@\s*X_shown|zip\([^)]*X_shown", code))
            calls_to_eval = max(1, direct)
        fwd_examples += calls_to_eval * n_shown
    return fwd_examples, n_calls


def round_cost_usd(rec: dict, rec_path: Path) -> float:
    if rec.get("cost_usd") is not None:
        return float(rec["cost_usd"])
    model = str(rec.get("editor_model", ""))
    u = rec.get("usage") or {}
    if model.startswith("gemini") and u:
        import time
        day = time.strftime("%Y-%m-%d", time.localtime(rec_path.stat().st_mtime))
        um = {
            "promptTokenCount": u.get("input_tokens") or 0,
            "cachedContentTokenCount": u.get("cache_read_input_tokens") or 0,
            "candidatesTokenCount": u.get("output_tokens") or 0,
        }
        c = gemini_cost_usd(model, um, day=day)
        if c is not None:
            return float(c)
    return 0.0


def mcnemar_pair(pred_ref: np.ndarray, pred_cand: np.ndarray, y: np.ndarray) -> dict:
    """Paired McNemar test comparing pred_cand (LLM->Num) vs pred_ref (Num only).

    b: pred_ref correct, pred_cand wrong.
    c: pred_ref wrong, pred_cand correct.
    """
    ok_ref = (pred_ref == y)
    ok_cand = (pred_cand == y)
    b = int((ok_ref & ~ok_cand).sum())
    c = int((~ok_ref & ok_cand).sum())
    n_disc = b + c
    if n_disc == 0:
        return {"b": 0, "c": 0, "net": 0, "n": int(len(y)),
                "exact_p": 1.0, "chi2_cc": 0.0, "chi2_cc_p": 1.0}
    exact_p = float(stats.binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    chi2_cc = float((max(0.0, abs(b - c) - 1.0) ** 2) / n_disc)
    chi2_cc_p = float(stats.chi2.sf(chi2_cc, df=1))
    return {"b": b, "c": c, "net": c - b, "n": int(len(y)),
            "exact_p": exact_p, "chi2_cc": chi2_cc, "chi2_cc_p": chi2_cc_p}


# --------------------------------------------------------------------------- per-folder runner
def _prepare_splits(arch: str, d: dict, include_test: bool) -> dict:
    if arch != "attn640":
        fb = d["feedback_idx"]
        splits = {
            "feedback": (d["X_pool"][fb], d["y_pool"][fb], None),
            "pool": (d["X_pool"], d["y_pool"], None),
            "dev": (d["X_dev"], d["y_dev"], None),
        }
        if include_test:
            splits["test"] = (d["X_test"], d["y_test"], None)
        return splits
    vocab = build_vocab(d["features"], d["pool_text"], n_words=640)
    Xp, Mp = attn_encode(d["pool_text"], vocab)
    Xd, Md = attn_encode(d["dev_text"], vocab)
    fb = d["feedback_idx"]
    splits = {
        "feedback": (Xp[fb], d["y_pool"][fb], Mp[fb]),
        "pool": (Xp, d["y_pool"], Mp),
        "dev": (Xd, d["y_dev"], Md),
    }
    if include_test:
        import pandas as pd
        test_texts = pd.read_csv(ROOT / "data" / "processed" / "test_HIDDEN.csv").text.tolist()
        Xt, Mt = attn_encode(test_texts, vocab)
        splits["test"] = (Xt, d["y_test"], Mt)
    return splits


def _traj_round_metrics(arch: str, traj_dir: Path, K: int, splits: dict,
                        Xp_tr, yp_tr, Mp_tr) -> tuple[list[dict], list[dict]]:
    """Load rounds 0..K, compute per-round alignment, magnitude/sparsity/rank, budget, and evals."""
    params_list = [dict(np.load(traj_dir / f"round{k:02d}_params.npz")) for k in range(K + 1)]
    recs = [json.load(open(traj_dir / f"round{k:02d}.json")) for k in range(1, K + 1)]
    primary_key = "E" if arch == "attn640" else ("W1" if "W1" in params_list[0] else _param_keys(params_list[0])[0])
    attn_keys = [k for k in ("Wq", "W_Q", "Wk", "W_K", "Wv", "W_V") if k in params_list[0]]

    cum_fwd = 0
    cum_sandbox_fwd = 0
    cum_out_tok = 0
    cum_think_tok = 0
    cum_usd = 0.0
    cum_wall = 0.0

    # Round 0 snapshot
    r0_eval = {sp: {k2: float(v2) for k2, v2 in eval_split(arch, params_list[0], *splits[sp]).items()
                    if k2 in ("acc", "ce")}
               for sp in ("feedback", "dev") + (("test",) if "test" in splits else ())}
    rounds_out = []
    for k in range(1, K + 1):
        rec_path = traj_dir / f"round{k:02d}.json"
        rec = recs[k - 1]
        p_prev, p_cur = params_list[k - 1], params_list[k]
        keys = _param_keys(p_prev)
        d_full = _flat_params(p_cur, keys) - _flat_params(p_prev, keys)
        d_prim = np.asarray(p_cur[primary_key], np.float64).ravel() - np.asarray(p_prev[primary_key], np.float64).ravel()
        d_attn = (_flat_params(p_cur, attn_keys) - _flat_params(p_prev, attn_keys)) if attn_keys else None

        grads = {sp: neg_grad(arch, p_prev, *splits[sp]) for sp in ("feedback", "pool", "dev")}
        align = {}
        for sp in ("feedback", "pool", "dev"):
            g_full = _flat_params(grads[sp], keys)
            g_prim = np.asarray(grads[sp][primary_key], np.float64).ravel()
            align[f"{sp}_full"] = cosine_sim(d_full, g_full)
            align[f"{sp}_primary"] = cosine_sim(d_prim, g_prim)
            if d_attn is not None:
                g_attn = _flat_params(grads[sp], attn_keys)
                align[f"{sp}_attn"] = cosine_sim(d_attn, g_attn)

        ds = delta_stats(arch, p_prev, p_cur)

        tool_log = traj_dir / f"round{k:02d}_toolcalls.jsonl"
        tool_state = traj_dir / f"round{k:02d}_toolstate.npz"
        n_shown = 16
        if tool_state.exists():
            n_shown = int(len(np.load(tool_state)["y_shown"]))
        sb_fwd, n_tc = estimate_sandbox_forward_examples(tool_log, n_shown=n_shown)

        u = rec.get("usage") or {}
        out_tok = int(u.get("output_tokens") or 0)
        think_tok = int(u.get("thinking_tokens") or 0)
        usd = round_cost_usd(rec, rec_path)
        wall = float(rec.get("wall_s") or 0.0)

        cum_fwd += 256  # 128 current-state eval + 128 candidate eval
        cum_sandbox_fwd += sb_fwd
        cum_out_tok += out_tok
        cum_think_tok += think_tok
        cum_usd += usd
        cum_wall += wall

        ev_cur = {sp: {k2: float(v2) for k2, v2 in eval_split(arch, p_cur, *splits[sp]).items()
                       if k2 in ("acc", "ce")}
                  for sp in ("feedback", "dev") + (("test",) if "test" in splits else ())}

        rounds_out.append({
            "round": k,
            "outcome": rec.get("outcome"),
            "ce_before": float(rec["ce_before"]),
            "ce_after": float(rec["ce_after"]),
            "align": align,
            "delta": ds,
            "budget": {
                "round_fwd_equiv": 256,
                "round_sandbox_fwd": sb_fwd,
                "cum_fwd_equiv": cum_fwd + cum_sandbox_fwd,
                "cum_harness_fwd": cum_fwd,
                "cum_sandbox_fwd": cum_sandbox_fwd,
                "round_output_tokens": out_tok,
                "round_thinking_tokens": think_tok,
                "cum_output_tokens": cum_out_tok,
                "cum_thinking_tokens": cum_think_tok,
                "round_cost_usd": usd,
                "cum_cost_usd": cum_usd,
                "round_wall_s": wall,
                "cum_wall_s": cum_wall,
                "tool_calls": n_tc,
            },
            "eval": ev_cur,
        })
    return rounds_out, [{"round": 0, "eval": r0_eval}] + rounds_out


def analyze_folder(folder: Path, d: dict, include_test: bool) -> dict | None:
    seeds_info = discover_seeds(folder)
    if not seeds_info:
        print(f"[warn] no completed seeds in {folder}, skipping", file=sys.stderr)
        return None
    sample_p0 = dict(np.load(seeds_info[0][1] / "theta0.npz"))
    arch = detect_arch(folder, sample_p0)
    hp = load_adamw_hparams(folder, arch)
    G, lr, wd, batch_size = hp["G"], hp["lr"], hp["wd"], hp["batch_size"]
    splits = _prepare_splits(arch, d, include_test=include_test)
    Xp_tr, yp_tr, Mp_tr = splits["pool"]
    snaps = sorted(set([s for s in ADAMW_SNAPS if s <= G] + [G]))

    per_seed: dict[str, dict] = {}
    max_replay_diff = 0.0

    for seed, sd, k_init, k_post in seeds_info:
        th0 = dict(np.load(sd / "theta0.npz"))
        ng_saved = dict(np.load(sd / "num_only.npz"))

        # Deterministic AdamW replay from theta0 with snapshot captures
        snap_params_ng: dict[int, dict] = {}
        def _ev_ng(p, _snaps=snap_params_ng):
            res = {sp: {k2: float(v2) for k2, v2 in eval_split(arch, p, *splits[sp]).items()
                        if k2 in ("acc", "ce")}
                   for sp in ("feedback", "dev") + (("test",) if include_test else ())}
            return res, {k: v.copy() for k, v in p.items()}

        ng_replay, ng_log = replay_adamw(arch, th0, Xp_tr, yp_tr, G, lr, wd, seed,
                                         batch_size=batch_size, eval_fn=_ev_ng,
                                         eval_steps=snaps, M=Mp_tr)
        diff = max(float(np.abs(ng_replay[k] - ng_saved[k]).max()) for k in ng_saved)
        max_replay_diff = max(max_replay_diff, diff)
        if diff >= 1e-5:
            raise RuntimeError(
                f"AdamW replay mismatch in {sd}: max_abs_diff={diff:.3e} >= 1e-5! "
                "Stopping before computing alignment metrics."
            )

        ng_curve = []
        prev_ng_p = th0
        for st, (ev_res, p_snap) in ng_log["curve"]:
            ds_from0 = delta_stats(arch, th0, p_snap)
            ds_step = delta_stats(arch, prev_ng_p, p_snap)
            prev_ng_p = p_snap
            ng_curve.append({
                "step": int(st),
                "fwd_equiv": int(3 * batch_size * st),
                "wall_s": float(ng_log["wall_s"] * (st / max(1, G))),
                "eval": ev_res,
                "delta_from_start": ds_from0,
                "delta_from_prev_snap": ds_step,
            })

        # Per-round metrics for both trajectories
        r_init, r0_init = _traj_round_metrics(arch, sd / "llm_from_init", k_init, splits, Xp_tr, yp_tr, Mp_tr)
        r_post, r0_post = _traj_round_metrics(arch, sd / "llm_after_num", k_post, splits, Xp_tr, yp_tr, Mp_tr)

        p_llm = dict(np.load(sd / "llm_from_init" / f"round{k_init:02d}_params.npz"))
        p_n2l = dict(np.load(sd / "llm_after_num" / f"round{k_post:02d}_params.npz"))

        # Replay AdamW from T_K(theta0)
        l2n_replay, l2n_log = replay_adamw(arch, p_llm, Xp_tr, yp_tr, G, lr, wd, seed,
                                           batch_size=batch_size, eval_fn=_ev_ng,
                                           eval_steps=snaps, M=Mp_tr)
        l2n_curve = []
        prev_l2n_p = p_llm
        llm_tot_fwd = r_init[-1]["budget"]["cum_fwd_equiv"]
        llm_tot_wall = r_init[-1]["budget"]["cum_wall_s"]
        llm_tot_tok = r_init[-1]["budget"]["cum_output_tokens"]
        llm_tot_usd = r_init[-1]["budget"]["cum_cost_usd"]
        for st, (ev_res, p_snap) in l2n_log["curve"]:
            l2n_curve.append({
                "step": int(st),
                "fwd_equiv": int(llm_tot_fwd + 3 * batch_size * st),
                "wall_s": float(llm_tot_wall + l2n_log["wall_s"] * (st / max(1, G))),
                "output_tokens": int(llm_tot_tok),
                "cost_usd": float(llm_tot_usd),
                "eval": ev_res,
                "delta_from_start": delta_stats(arch, p_llm, p_snap),
                "delta_from_prev_snap": delta_stats(arch, prev_l2n_p, p_snap),
            })
            prev_l2n_p = p_snap

        # Iso-round K in {1, 2, 3} + strict matched K = min(k_init, k_post)
        k_matched = min(k_init, k_post)
        iso_rounds: dict[str, dict] = {}
        ks_to_eval = sorted(set([k for k in ISO_ROUNDS if k <= k_init] + [k_matched]))
        for kr in ks_to_eval:
            p_k_init = dict(np.load(sd / "llm_from_init" / f"round{kr:02d}_params.npz"))
            p_k_l2n, _ = replay_adamw(arch, p_k_init, Xp_tr, yp_tr, G, lr, wd, seed,
                                      batch_size=batch_size, M=Mp_tr)
            entry = {
                "llm_only": r_init[kr - 1]["eval"],
                "llm_then_num": {sp: {k2: float(v2) for k2, v2 in eval_split(arch, p_k_l2n, *splits[sp]).items()
                                      if k2 in ("acc", "ce")}
                                 for sp in ("feedback", "dev") + (("test",) if include_test else ())},
            }
            if kr <= k_post:
                entry["num_then_llm"] = r_post[kr - 1]["eval"]
                entry["delta_s"] = {
                    sp: float(entry["num_then_llm"][sp]["acc"] - entry["llm_then_num"][sp]["acc"])
                    for sp in ("dev",) + (("test",) if include_test else ())
                }
            if kr == k_matched and include_test:
                ev_ng_t = eval_split(arch, ng_saved, *splits["test"])
                ev_l2n_t = eval_split(arch, p_k_l2n, *splits["test"])
                entry["mcnemar_test"] = mcnemar_pair(ev_ng_t["pred"], ev_l2n_t["pred"], splits["test"][1])
            iso_rounds[str(kr)] = entry

        # Iso-cost USD slices ($0.50, $1.00)
        iso_cost = {}
        for cap in ISO_COSTS_USD:
            ok_init = [r for r in r_init if r["budget"]["cum_cost_usd"] <= cap + 1e-9]
            ok_post = [r for r in r_post if r["budget"]["cum_cost_usd"] <= cap + 1e-9]
            k_c_init = ok_init[-1]["round"] if ok_init else 0
            k_c_post = ok_post[-1]["round"] if ok_post else 0
            ev_c_init = ok_init[-1]["eval"] if ok_init else r0_init[0]["eval"]
            ev_c_post = ok_post[-1]["eval"] if ok_post else r0_post[0]["eval"]
            if str(k_c_init) in iso_rounds:
                ev_c_l2n = iso_rounds[str(k_c_init)]["llm_then_num"]
            elif k_c_init == 0:
                ev_c_l2n = ng_curve[-1]["eval"]
            else:
                p_ci = dict(np.load(sd / "llm_from_init" / f"round{k_c_init:02d}_params.npz"))
                p_ci_l2n, _ = replay_adamw(arch, p_ci, Xp_tr, yp_tr, G, lr, wd, seed,
                                           batch_size=batch_size, M=Mp_tr)
                ev_c_l2n = {sp: {k2: float(v2) for k2, v2 in eval_split(arch, p_ci_l2n, *splits[sp]).items()
                                 if k2 in ("acc", "ce")}
                            for sp in ("feedback", "dev") + (("test",) if include_test else ())}
            iso_cost[f"${cap:.2f}"] = {
                "k_init": k_c_init, "k_post": k_c_post,
                "llm_only": ev_c_init, "num_then_llm": ev_c_post, "llm_then_num": ev_c_l2n,
            }

        # Cumulative update alignment: LLM(theta0)-theta0 vs AdamW(theta0)-theta0 & vs -grads(theta0)
        keys = _param_keys(th0)
        prim_k = "E" if arch == "attn640" else ("W1" if "W1" in th0 else keys[0])
        d_llm_tot = _flat_params(p_llm, keys) - _flat_params(th0, keys)
        d_ng_tot = _flat_params(ng_saved, keys) - _flat_params(th0, keys)
        d_llm_prim = np.asarray(p_llm[prim_k], np.float64).ravel() - np.asarray(th0[prim_k], np.float64).ravel()
        d_ng_prim = np.asarray(ng_saved[prim_k], np.float64).ravel() - np.asarray(th0[prim_k], np.float64).ravel()
        g0 = {sp: neg_grad(arch, th0, *splits[sp]) for sp in ("feedback", "pool", "dev")}
        cum_align = {
            "llm_vs_adamw_full": cosine_sim(d_llm_tot, d_ng_tot),
            "llm_vs_adamw_primary": cosine_sim(d_llm_prim, d_ng_prim),
            "adamw_vs_fb_full": cosine_sim(d_ng_tot, _flat_params(g0["feedback"], keys)),
            "adamw_vs_pool_full": cosine_sim(d_ng_tot, _flat_params(g0["pool"], keys)),
            "adamw_vs_dev_full": cosine_sim(d_ng_tot, _flat_params(g0["dev"], keys)),
            "llm_cum_vs_fb_full": cosine_sim(d_llm_tot, _flat_params(g0["feedback"], keys)),
            "llm_cum_vs_pool_full": cosine_sim(d_llm_tot, _flat_params(g0["pool"], keys)),
            "llm_cum_vs_dev_full": cosine_sim(d_llm_tot, _flat_params(g0["dev"], keys)),
        }

        # Unit norms + lexicon survival
        surv = lexicon_survival(arch, p_llm, l2n_replay)
        top2 = np.array(surv["top2_units"], dtype=int)
        unit_norms = {
            "theta0": unit_norms_summary(arch, th0, top2_idx=top2),
            "llm_only": unit_norms_summary(arch, p_llm, top2_idx=top2),
            "num_only": unit_norms_summary(arch, ng_saved, top2_idx=top2),
            "llm_then_num": unit_norms_summary(arch, l2n_replay, top2_idx=top2),
            "num_then_llm": unit_norms_summary(arch, p_n2l, top2_idx=top2),
        }

        # Early-stopped AdamW control within editing wall-clock budget (and 50k cap)
        wall_budget = max(r_init[-1]["budget"]["cum_wall_s"], r_post[-1]["budget"]["cum_wall_s"])
        max_cap = int(PROTOCOL["matched_wallclock_cap_steps"])
        es_steps = sorted(set([s for s in EARLY_STOP_STEPS if s <= max_cap] + [max_cap]))
        early_stop_res = {}
        for label, p_start in (("from_theta0", th0), ("from_num_only", ng_saved)):
            def _es_ev(p):
                ev_d = eval_split(arch, p, *splits["dev"])
                return {"dev_acc": ev_d["acc"], "dev_ce": ev_d["ce"], "p": p}
            p_end, es_log = replay_adamw(arch, p_start, Xp_tr, yp_tr, max_cap, lr, wd, seed,
                                         batch_size=batch_size, eval_fn=_es_ev, eval_steps=es_steps,
                                         time_budget_s=wall_budget, M=Mp_tr)
            best_ce_pt = min(es_log["curve"], key=lambda x: x[1]["dev_ce"])
            best_acc_pt = max(es_log["curve"], key=lambda x: x[1]["dev_acc"])
            early_stop_res[label] = {}
            for crit, (b_step, b_data) in (("best_dev_ce", best_ce_pt), ("best_dev_acc", best_acc_pt)):
                ev_b = {sp: {k2: float(v2) for k2, v2 in eval_split(arch, b_data["p"], *splits[sp]).items()
                             if k2 in ("acc", "ce")}
                        for sp in ("feedback", "dev") + (("test",) if include_test else ())}
                early_stop_res[label][crit] = {
                    "step": int(b_step),
                    "fwd_equiv": int(3 * batch_size * b_step + (0 if label == "from_theta0" else 3 * batch_size * G)),
                    "wall_s": float(es_log["wall_s"] * (b_step / max(1, es_log["steps"]))),
                    "total_steps_in_budget": int(es_log["steps"]),
                    "total_wall_s": float(es_log["wall_s"]),
                    "eval": ev_b,
                }
            # Also record final unstopped point
            ev_end = {sp: {k2: float(v2) for k2, v2 in eval_split(arch, p_end, *splits[sp]).items()
                           if k2 in ("acc", "ce")}
                      for sp in ("feedback", "dev") + (("test",) if include_test else ())}
            early_stop_res[label]["unstopped_final"] = {
                "step": int(es_log["steps"]), "wall_s": float(es_log["wall_s"]), "eval": ev_end
            }

        # Paired McNemar (LLM->Num vs Num only) at full K_init and matched K_matched
        mcnemar = {}
        ev_ng_dev = eval_split(arch, ng_saved, *splits["dev"])
        ev_l2n_dev = eval_split(arch, l2n_replay, *splits["dev"])
        mcnemar["dev"] = mcnemar_pair(ev_ng_dev["pred"], ev_l2n_dev["pred"], splits["dev"][1])
        if include_test:
            ev_ng_test = eval_split(arch, ng_saved, *splits["test"])
            ev_l2n_test = eval_split(arch, l2n_replay, *splits["test"])
            mcnemar["test"] = mcnemar_pair(ev_ng_test["pred"], ev_l2n_test["pred"], splits["test"][1])
            mcnemar["test_preds"] = {
                "num_only_correct": (ev_ng_test["pred"] == splits["test"][1]).astype(np.int8).tolist(),
                "llm_then_num_correct": (ev_l2n_test["pred"] == splits["test"][1]).astype(np.int8).tolist(),
            }

        per_seed[str(seed)] = {
            "seed": seed, "K_init": k_init, "K_post": k_post, "K_matched": k_matched,
            "num_only_replay_max_abs_diff": diff,
            "rounds_init": r_init, "rounds_post": r_post,
            "r0_init": r0_init[0]["eval"], "r0_post": r0_post[0]["eval"],
            "adamw_num_only_curve": ng_curve,
            "adamw_llm_then_num_curve": l2n_curve,
            "cum_align": cum_align,
            "cum_delta_llm_only": delta_stats(arch, th0, p_llm),
            "cum_delta_num_only": delta_stats(arch, th0, ng_saved),
            "cum_delta_num_then_llm": delta_stats(arch, ng_saved, p_n2l),
            "cum_delta_llm_then_num": delta_stats(arch, p_llm, l2n_replay),
            "unit_norms": unit_norms,
            "lexicon_survival": surv,
            "iso_rounds": iso_rounds,
            "iso_cost_usd": iso_cost,
            "early_stop_wallclock": early_stop_res,
            "mcnemar": mcnemar,
        }
        print(f"[{folder.name} seed {seed}] arch={arch} K={k_init}/{k_post} "
              f"replay_diff={diff:.2e} top2_surv={surv['top2_cos_mean']:.3f} "
              f"rest_surv={surv['rest_cos_mean']:.3f}" if surv["rest_cos_mean"] is not None else
              f"[{folder.name} seed {seed}] arch={arch} K={k_init}/{k_post} replay_diff={diff:.2e}")

    # ------------------------------------------------------------------ aggregate across seeds
    skeys = [str(s[0]) for s in seeds_info]
    agg = _aggregate_folder(per_seed, skeys, include_test)
    return {
        "name": folder.name,
        "path": str(folder.relative_to(ROOT)),
        "arch": arch,
        "hparams": hp,
        "seeds": [s[0] for s in seeds_info],
        "max_replay_diff": max_replay_diff,
        "per_seed": per_seed,
        "aggregate": agg,
    }


def _mean_sd(vals: list[float | None]) -> dict:
    clean = [float(v) for v in vals if v is not None and not math.isnan(v)]
    if not clean:
        return {"mean": None, "sd": None, "n": 0}
    return {
        "mean": float(np.mean(clean)),
        "sd": float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0,
        "n": len(clean),
    }


def _aggregate_folder(per_seed: dict, skeys: list[str], include_test: bool) -> dict:
    agg: dict = {}
    # 1. Per-round alignment + delta stats
    for traj_key in ("rounds_init", "rounds_post"):
        min_k = min(len(per_seed[s][traj_key]) for s in skeys)
        by_round = []
        for idx in range(min_k):
            rs = [per_seed[s][traj_key][idx] for s in skeys]
            row = {"round": idx + 1, "n_accepted": sum(r["outcome"] == "accepted" for r in rs)}
            for ak in ("feedback_full", "pool_full", "dev_full", "feedback_primary", "pool_primary", "dev_primary"):
                row[f"cos_{ak}"] = _mean_sd([r["align"].get(ak) for r in rs])
            for dk in ("l2_norm", "frac_changed", "eff_rank"):
                row[dk] = _mean_sd([r["delta"].get(dk) for r in rs])
            for sp in ("feedback", "dev") + (("test",) if include_test else ()):
                row[f"{sp}_acc"] = _mean_sd([r["eval"][sp]["acc"] for r in rs])
            for bk in ("cum_fwd_equiv", "cum_output_tokens", "cum_thinking_tokens", "cum_cost_usd", "cum_wall_s"):
                row[bk] = _mean_sd([r["budget"][bk] for r in rs])
            by_round.append(row)
        # Accepted-only overall means across all rounds
        all_acc = [r for s in skeys for r in per_seed[s][traj_key] if r["outcome"] == "accepted"]
        overall = {
            f"cos_{ak}": _mean_sd([r["align"].get(ak) for r in all_acc])
            for ak in ("feedback_full", "pool_full", "dev_full", "feedback_primary", "pool_primary", "dev_primary")
        }
        overall.update({dk: _mean_sd([r["delta"].get(dk) for r in all_acc])
                        for dk in ("l2_norm", "frac_changed", "eff_rank")})
        agg[traj_key] = {"by_round": by_round, "accepted_overall": overall}

    # 2. Cumulative delta & alignment
    agg["cum_align"] = {
        k: _mean_sd([per_seed[s]["cum_align"][k] for s in skeys])
        for k in per_seed[skeys[0]]["cum_align"]
    }
    for ck in ("cum_delta_llm_only", "cum_delta_num_only", "cum_delta_num_then_llm", "cum_delta_llm_then_num"):
        agg[ck] = {dk: _mean_sd([per_seed[s][ck][dk] for s in skeys])
                   for dk in ("l2_norm", "frac_changed", "eff_rank")}

    # 3. Unit norms & lexicon survival
    agg["unit_norms"] = {
        cond: {
            "top2_mean": _mean_sd([per_seed[s]["unit_norms"][cond]["top2_mean"] for s in skeys]),
            "rest_mean": _mean_sd([per_seed[s]["unit_norms"][cond]["rest_mean"] for s in skeys]),
        }
        for cond in per_seed[skeys[0]]["unit_norms"]
    }
    agg["lexicon_survival"] = {
        k: _mean_sd([per_seed[s]["lexicon_survival"].get(k) for s in skeys])
        for k in ("top2_cos_mean", "rest_cos_mean", "top2_norm_ratio", "rest_norm_ratio",
                  "w2_top2_cos_mean", "w2_rest_cos_mean")
    }

    # 4. Early-stopped wall-clock AdamW control
    es_agg = {}
    for start in ("from_theta0", "from_num_only"):
        es_agg[start] = {}
        for crit in ("best_dev_ce", "best_dev_acc", "unstopped_final"):
            es_agg[start][crit] = {
                "step": _mean_sd([per_seed[s]["early_stop_wallclock"][start][crit]["step"] for s in skeys]),
                "wall_s": _mean_sd([per_seed[s]["early_stop_wallclock"][start][crit]["wall_s"] for s in skeys]),
            }
            for sp in ("dev",) + (("test",) if include_test else ()):
                es_agg[start][crit][f"{sp}_acc"] = _mean_sd(
                    [per_seed[s]["early_stop_wallclock"][start][crit]["eval"][sp]["acc"] for s in skeys])
    agg["early_stop_wallclock"] = es_agg

    # 5. Matched-K & iso-round summary
    common_ks = sorted(set.intersection(*(set(per_seed[s]["iso_rounds"].keys()) for s in skeys)), key=int)
    agg["iso_rounds"] = {}
    for kstr in common_ks:
        entry = {}
        for cond in ("llm_only", "llm_then_num", "num_then_llm"):
            if all(cond in per_seed[s]["iso_rounds"][kstr] for s in skeys):
                entry[cond] = {
                    f"{sp}_acc": _mean_sd([per_seed[s]["iso_rounds"][kstr][cond][sp]["acc"] for s in skeys])
                    for sp in ("dev",) + (("test",) if include_test else ())
                }
        if all("delta_s" in per_seed[s]["iso_rounds"][kstr] for s in skeys):
            entry["delta_s"] = {
                sp: _mean_sd([per_seed[s]["iso_rounds"][kstr]["delta_s"][sp] for s in skeys])
                for sp in ("dev",) + (("test",) if include_test else ())
            }
        agg["iso_rounds"][kstr] = entry

    # Iso-cost USD summary
    agg["iso_cost_usd"] = {}
    for cap_str in [f"${c:.2f}" for c in ISO_COSTS_USD]:
        agg["iso_cost_usd"][cap_str] = {
            "k_init": _mean_sd([per_seed[s]["iso_cost_usd"][cap_str]["k_init"] for s in skeys]),
            "k_post": _mean_sd([per_seed[s]["iso_cost_usd"][cap_str]["k_post"] for s in skeys]),
        }
        for cond in ("llm_only", "num_then_llm", "llm_then_num"):
            agg["iso_cost_usd"][cap_str][cond] = {
                f"{sp}_acc": _mean_sd([per_seed[s]["iso_cost_usd"][cap_str][cond][sp]["acc"] for s in skeys])
                for sp in ("dev",) + (("test",) if include_test else ())
            }

    # 6. McNemar pooled
    mc_agg = {}
    for sp in ("dev",) + (("test",) if include_test else ()):
        bs = [per_seed[s]["mcnemar"][sp]["b"] for s in skeys]
        cs = [per_seed[s]["mcnemar"][sp]["c"] for s in skeys]
        B, C = sum(bs), sum(cs)
        nd = B + C
        exact_p = float(stats.binomtest(min(B, C), n=nd, p=0.5, alternative="two-sided").pvalue) if nd else 1.0
        chi2_cc = float((max(0.0, abs(B - C) - 1.0) ** 2) / nd) if nd else 0.0
        chi2_p = float(stats.chi2.sf(chi2_cc, df=1)) if nd else 1.0
        mc_agg[sp] = {
            "b_sum": B, "c_sum": C, "net_sum": C - B,
            "exact_p_pooled": exact_p, "chi2_cc_pooled": chi2_cc, "chi2_cc_p_pooled": chi2_p,
            "per_seed": {s: per_seed[s]["mcnemar"][sp] for s in skeys},
        }
        if sp == "test":
            # Sentence-level paired test across the 1,821 unique test sentences (mean acc across seeds)
            n_ok = np.mean([per_seed[s]["mcnemar"]["test_preds"]["num_only_correct"] for s in skeys], axis=0)
            l_ok = np.mean([per_seed[s]["mcnemar"]["test_preds"]["llm_then_num_correct"] for s in skeys], axis=0)
            diff_sent = l_ok - n_ok
            pos_sent = int((diff_sent > 1e-12).sum())
            neg_sent = int((diff_sent < -1e-12).sum())
            sent_p = float(stats.binomtest(min(pos_sent, neg_sent), n=pos_sent + neg_sent,
                                           p=0.5).pvalue) if (pos_sent + neg_sent) else 1.0
            mc_agg[sp]["sentence_level"] = {
                "n_sentences": int(len(diff_sent)),
                "llm_then_num_better": pos_sent,
                "num_only_better": neg_sent,
                "tied": int(len(diff_sent) - pos_sent - neg_sent),
                "sign_test_p": sent_p,
            }
    agg["mcnemar"] = mc_agg
    return agg


# --------------------------------------------------------------------------- markdown tables
def _fmt_ms(d: dict, prec: int = 3) -> str:
    if d is None or d.get("mean") is None:
        return "—"
    return f"{d['mean']:.{prec}f} ± {d['sd']:.{prec}f}"


def write_tables(results: list[dict], outdir: Path, include_test: bool) -> str:
    L = ["# Trajectory, Alignment, Budget & McNemar Analysis", ""]
    eval_sp = "test" if include_test else "dev"

    for res in results:
        agg = res["aggregate"]
        skeys = [str(s) for s in res["seeds"]]
        L += [
            f"## Dataset / Run: `{res['path']}` (arch=`{res['arch']}`, seeds={res['seeds']}, "
            f"max replay diff=`{res['max_replay_diff']:.2e}`)",
            "",
        ]

        # Metric 1: Direction alignment
        L += [
            "### 1. Direction Alignment: cos(Δθ_k, −∇L(θ_{k−1}))",
            "",
            "| Trajectory | Round / Scope | cos w/ −∇L_fb (full) | cos w/ −∇L_pool (full) | cos w/ −∇L_dev (full) | "
            "cos w/ −∇L_fb (W1/E) | cos w/ −∇L_pool (W1/E) | cos w/ −∇L_dev (W1/E) | accepted |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for label, key in (("LLM only", "rounds_init"), ("Num → LLM", "rounds_post")):
            for row in agg[key]["by_round"]:
                L.append(
                    f"| {label} | round {row['round']} | "
                    f"{_fmt_ms(row['cos_feedback_full'])} | {_fmt_ms(row['cos_pool_full'])} | {_fmt_ms(row['cos_dev_full'])} | "
                    f"{_fmt_ms(row['cos_feedback_primary'])} | {_fmt_ms(row['cos_pool_primary'])} | {_fmt_ms(row['cos_dev_primary'])} | "
                    f"{row['n_accepted']}/{len(skeys)} |"
                )
            ov = agg[key]["accepted_overall"]
            L.append(
                f"| **{label}** | **accepted mean** | "
                f"**{_fmt_ms(ov['cos_feedback_full'])}** | **{_fmt_ms(ov['cos_pool_full'])}** | **{_fmt_ms(ov['cos_dev_full'])}** | "
                f"**{_fmt_ms(ov['cos_feedback_primary'])}** | **{_fmt_ms(ov['cos_pool_primary'])}** | **{_fmt_ms(ov['cos_dev_primary'])}** | — |"
            )
        ca = agg["cum_align"]
        L += [
            "",
            f"Cumulative direction comparisons (from θ0): "
            f"`cos(T_K(θ0)−θ0, N_G(θ0)−θ0)` = full {_fmt_ms(ca['llm_vs_adamw_full'])}, W1/E {_fmt_ms(ca['llm_vs_adamw_primary'])}; "
            f"`cos(N_G(θ0)−θ0, −∇L_pool(θ0))` = {_fmt_ms(ca['adamw_vs_pool_full'])}; "
            f"`cos(T_K(θ0)−θ0, −∇L_pool(θ0))` = {_fmt_ms(ca['llm_cum_vs_pool_full'])}.",
            "",
        ]

        # Metric 2: Magnitude, sparsity, effective rank, unit norms
        L += [
            "### 2. Magnitude, Sparsity & Effective Rank",
            "",
            "| Trajectory / Step | ‖Δθ‖₂ | frac changed (>1e-6) | eff rank(ΔW1/ΔE) |",
            "|---|---|---|---|",
        ]
        for label, key in (("LLM only (per accepted round)", "rounds_init"),
                           ("Num → LLM (per accepted round)", "rounds_post")):
            ov = agg[key]["accepted_overall"]
            L.append(f"| {label} | {_fmt_ms(ov['l2_norm'], 2)} | {_fmt_ms(ov['frac_changed'], 4)} | {_fmt_ms(ov['eff_rank'], 2)} |")
        for label, key in (("LLM only (cumulative T_K−θ0)", "cum_delta_llm_only"),
                           ("Num only (cumulative N_G−θ0)", "cum_delta_num_only"),
                           ("Num → LLM (cumulative T_K(N_G)−N_G)", "cum_delta_num_then_llm"),
                           ("LLM → Num (AdamW delta N_G(T_K)−T_K)", "cum_delta_llm_then_num")):
            d_c = agg[key]
            L.append(f"| {label} | {_fmt_ms(d_c['l2_norm'], 2)} | {_fmt_ms(d_c['frac_changed'], 4)} | {_fmt_ms(d_c['eff_rank'], 2)} |")

        L += [
            "",
            "Per-hidden-unit W1/E L2 norms (mean ± SD across seeds; top-2 selected per seed on `T_K(θ0)`):",
            "",
            "| State | Top-2 LLM units norm | Remaining units norm |",
            "|---|---|---|",
        ]
        for label, cond in (("θ0", "theta0"), ("LLM only T_K(θ0)", "llm_only"),
                            ("Num only N_G(θ0)", "num_only"),
                            ("LLM → Num N_G(T_K(θ0))", "llm_then_num"),
                            ("Num → LLM T_K(N_G(θ0))", "num_then_llm")):
            un = agg["unit_norms"][cond]
            L.append(f"| {label} | {_fmt_ms(un['top2_mean'], 3)} | {_fmt_ms(un['rest_mean'], 3)} |")
        L.append("")

        # Metric 3: Lexicon-unit survival
        ls = agg["lexicon_survival"]
        L += [
            "### 3. Lexicon-Unit Survival (`LLM → Num`: `T_K(θ0)` vs `N_G(T_K(θ0))`)",
            "",
            "| Group | W1/E cosine similarity | W1/E norm ratio (after/before) | W2 column cosine |",
            "|---|---|---|---|",
            f"| Top-2 largest-norm LLM units | {_fmt_ms(ls['top2_cos_mean'], 4)} | {_fmt_ms(ls['top2_norm_ratio'], 3)} | {_fmt_ms(ls['w2_top2_cos_mean'], 4)} |",
            f"| Remaining units | {_fmt_ms(ls['rest_cos_mean'], 4)} | {_fmt_ms(ls['rest_norm_ratio'], 3)} | {_fmt_ms(ls['w2_rest_cos_mean'], 4)} |",
            "",
        ]

        # Metric 4: Four-axis budget, iso-round, iso-cost, early-stopped AdamW
        L += [
            "### 4. Four-Axis Budget, Iso-Round, Iso-Cost & Early-Stopped Wall-Clock Controls",
            "",
            "#### Iso-round slices (matched K)",
            "",
            "| K | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | Δ_s (dev) |" +
            (" LLM only (test) | LLM → Num (test) | Num → LLM (test) | Δ_s (test) |" if include_test else ""),
            "|---|---|---|---|---|" + ("---|---|---|---|" if include_test else ""),
        ]
        for kstr, entry in agg["iso_rounds"].items():
            row = (f"| {kstr} | {_fmt_ms(entry['llm_only']['dev_acc'], 4)} | "
                   f"{_fmt_ms(entry['llm_then_num']['dev_acc'], 4)} | "
                   f"{_fmt_ms(entry.get('num_then_llm', {}).get('dev_acc'), 4)} | "
                   f"{_fmt_ms(entry.get('delta_s', {}).get('dev'), 4)} |")
            if include_test:
                row += (f" {_fmt_ms(entry['llm_only']['test_acc'], 4)} | "
                        f"{_fmt_ms(entry['llm_then_num']['test_acc'], 4)} | "
                        f"{_fmt_ms(entry.get('num_then_llm', {}).get('test_acc'), 4)} | "
                        f"{_fmt_ms(entry.get('delta_s', {}).get('test'), 4)} |")
            L.append(row)

        L += [
            "",
            "#### Iso-cost USD slices (step-wise latest round within budget)",
            "",
            "| Budget | mean K_init / K_post | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) |" +
            (" LLM only (test) | LLM → Num (test) | Num → LLM (test) |" if include_test else ""),
            "|---|---|---|---|---|" + ("---|---|---|" if include_test else ""),
        ]
        for cap_str, entry in agg["iso_cost_usd"].items():
            row = (f"| {cap_str} | {entry['k_init']['mean']:.1f} / {entry['k_post']['mean']:.1f} | "
                   f"{_fmt_ms(entry['llm_only']['dev_acc'], 4)} | "
                   f"{_fmt_ms(entry['llm_then_num']['dev_acc'], 4)} | "
                   f"{_fmt_ms(entry['num_then_llm']['dev_acc'], 4)} |")
            if include_test:
                row += (f" {_fmt_ms(entry['llm_only']['test_acc'], 4)} | "
                        f"{_fmt_ms(entry['llm_then_num']['test_acc'], 4)} | "
                        f"{_fmt_ms(entry['num_then_llm']['test_acc'], 4)} |")
            L.append(row)

        es = agg["early_stop_wallclock"]
        L += [
            "",
            "#### Early-stopped AdamW control within editing wall-clock budget (≤ 50k steps)",
            "",
            "| Start | Criterion | Step selected | Wall s | Dev acc |" + (" Test acc |" if include_test else ""),
            "|---|---|---|---|---|" + ("---|" if include_test else ""),
        ]
        for st_lab, st_k in (("θ0", "from_theta0"), ("N_G(θ0)", "from_num_only")):
            for cr_lab, cr_k in (("best dev CE (early stop)", "best_dev_ce"),
                                 ("best dev acc (early stop)", "best_dev_acc"),
                                 ("unstopped 50k cap", "unstopped_final")):
                e = es[st_k][cr_k]
                row = f"| {st_lab} | {cr_lab} | {e['step']['mean']:,.0f} | {e['wall_s']['mean']:.2f} | {_fmt_ms(e['dev_acc'], 4)} |"
                if include_test:
                    row += f" {_fmt_ms(e['test_acc'], 4)} |"
                L.append(row)

        # Summary of cumulative 4-axis budgets at final round
        r_i_end = agg["rounds_init"]["by_round"][-1]
        r_p_end = agg["rounds_post"]["by_round"][-1]
        L += [
            "",
            f"Final round budgets (`K_init={len(agg['rounds_init']['by_round'])}`, `K_post={len(agg['rounds_post']['by_round'])}`): "
            f"LLM-only = {r_i_end['cum_fwd_equiv']['mean']:,.0f} fwd-equiv (1×), "
            f"{r_i_end['cum_output_tokens']['mean']:,.0f} output+thinking tok, "
            f"${r_i_end['cum_cost_usd']['mean']:.2f}, {r_i_end['cum_wall_s']['mean']:.1f}s; "
            f"Num→LLM = {r_p_end['cum_fwd_equiv']['mean']:,.0f} editing fwd-equiv + {3*res['hparams']['batch_size']*res['hparams']['G']:,} AdamW fwd-equiv (3×), "
            f"{r_p_end['cum_output_tokens']['mean']:,.0f} output+thinking tok, "
            f"${r_p_end['cum_cost_usd']['mean']:.2f}, {r_p_end['cum_wall_s']['mean']:.1f}s.",
            "",
        ]

        # Metric 5: McNemar
        mc = agg["mcnemar"][eval_sp]
        L += [
            f"### 5. Paired McNemar Test (`LLM → Num` vs `Num only` on `{eval_sp}`, n={mc['per_seed'][skeys[0]]['n']})",
            "",
            "| Seed | b (Num✓, LLM→Num✗) | c (Num✗, LLM→Num✓) | Net (c − b) | Exact binomial p | Continuity-corr χ² p |",
            "|---|---|---|---|---|---|",
        ]
        for s in skeys:
            m = mc["per_seed"][s]
            L.append(f"| {s} | {m['b']} | {m['c']} | {m['net']:+d} | {m['exact_p']:.4g} | {m['chi2_cc_p']:.4g} |")
        L.append(f"| **Pooled ({len(skeys)} seeds)** | **{mc['b_sum']}** | **{mc['c_sum']}** | **{mc['net_sum']:+d}** | "
                 f"**{mc['exact_p_pooled']:.4g}** | **{mc['chi2_cc_p_pooled']:.4g}** |")
        if "sentence_level" in mc:
            sl = mc["sentence_level"]
            L += [
                "",
                f"*Note:* Pooled discordant counts sum across {len(skeys)} seeds on the same {sl['n_sentences']} test sentences. "
                f"At the unique-sentence level (mean accuracy across {len(skeys)} seeds), `LLM → Num` beats `Num only` on "
                f"**{sl['llm_then_num_better']}** sentences vs **{sl['num_only_better']}** worse ({sl['tied']} tied; "
                f"exact sign-test p = {sl['sign_test_p']:.4g}).",
            ]
        L.append("")

    # Cross-folder comparison table if >1 folder analyzed
    if len(results) > 1:
        L += [
            "## Cross-Run Comparison (Matched K = min(K_init, K_post), plus K=2 slice)",
            "",
            "| Run | Arch | Seeds | Matched K | Num only (dev) | LLM only@K (dev) | LLM→Num@K (dev) | Num→LLM@K (dev) | Δ_s@K (dev) | Δ_s@K=2 (dev) | Cost/seed |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for res in results:
            agg = res["aggregate"]
            km = str(min(per_seed["K_matched"] for per_seed in res["per_seed"].values()))
            entry = agg["iso_rounds"].get(km, {})
            entry2 = agg["iso_rounds"].get("2", {})
            ng_dev = _mean_sd([res["per_seed"][str(s)]["adamw_num_only_curve"][-1]["eval"]["dev"]["acc"]
                               for s in res["seeds"]])
            c_tot = (agg["rounds_init"]["by_round"][-1]["cum_cost_usd"]["mean"]
                     + agg["rounds_post"]["by_round"][-1]["cum_cost_usd"]["mean"])
            L.append(
                f"| `{res['name']}` | `{res['arch']}` | {len(res['seeds'])} | {km} | "
                f"{_fmt_ms(ng_dev, 4)} | "
                f"{_fmt_ms(entry.get('llm_only', {}).get('dev_acc'), 4)} | "
                f"{_fmt_ms(entry.get('llm_then_num', {}).get('dev_acc'), 4)} | "
                f"{_fmt_ms(entry.get('num_then_llm', {}).get('dev_acc'), 4)} | "
                f"{_fmt_ms(entry.get('delta_s', {}).get('dev'), 4)} | "
                f"{_fmt_ms(entry2.get('delta_s', {}).get('dev'), 4)} | "
                f"${c_tot:.2f} |"
            )
        L.append("")

    txt = "\n".join(L)
    (outdir / "tables.md").write_text(txt)
    return txt


# --------------------------------------------------------------------------- figures
def make_figures(results: list[dict], outdir: Path, include_test: bool) -> list[Path]:
    written: list[Path] = []
    # Primary detailed figures for the main study (or first result if main absent)
    primary = next((r for r in results if r["name"] == "main"), results[0])
    agg = primary["aggregate"]
    skeys = [str(s) for s in primary["seeds"]]
    eval_sp = "test" if include_test else "dev"

    # Fig 1: Direction alignment across editing rounds
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.4), sharey=True)
    for ax, (title, key) in zip(axs, [("LLM only  T_k(θ0)", "rounds_init"),
                                      ("Num → LLM  T_k(N_G(θ0))", "rounds_post")]):
        by_r = agg[key]["by_round"]
        ks = [r["round"] for r in by_r]
        for sp, col, lab in [("feedback", BLUE, "−∇L_fb"),
                             ("pool", AQUA, "−∇L_pool"),
                             ("dev", ORANGE, "−∇L_dev")]:
            ys = [r[f"cos_{sp}_full"]["mean"] for r in by_r]
            sds = [r[f"cos_{sp}_full"]["sd"] or 0.0 for r in by_r]
            xs = [k for k, y in zip(ks, ys) if y is not None]
            y_clean = np.array([y for y in ys if y is not None])
            sd_clean = np.array([sd for y, sd in zip(ys, sds) if y is not None])
            if len(xs):
                ax.plot(xs, y_clean, marker="o", ms=4, lw=1.8, color=col, label=f"{lab} (full)")
                ax.fill_between(xs, y_clean - sd_clean, y_clean + sd_clean, color=col, alpha=0.14)
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_xlabel("editing round k")
        ax.set_title(title, loc="left", fontsize=10)
    axs[0].set_ylabel("cosine similarity cos(Δθ_k, −∇L)")
    axs[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle(f"Update direction alignment with gradients ({primary['name']}, {len(skeys)} seeds)",
                 x=0.01, ha="left", fontsize=11)
    p1 = outdir / "traj_alignment.png"
    fig.savefig(p1)
    plt.close(fig)
    written.append(p1)

    # Fig 2: Magnitude, effective rank & lexicon-unit survival
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.5))
    # 2a: per-round ||Δθ_k||_2 and eff_rank
    ax = axs[0]
    for lab, key, col in [("LLM only", "rounds_init", BLUE), ("Num → LLM", "rounds_post", ORANGE)]:
        by_r = agg[key]["by_round"]
        ks = [r["round"] for r in by_r]
        ys = [r["l2_norm"]["mean"] or 0.0 for r in by_r]
        ax.plot(ks, ys, marker="o", ms=4, lw=1.8, color=col, label=lab)
    ax.set_xlabel("editing round k")
    ax.set_ylabel("‖Δθ_k‖₂")
    ax.set_title("Step magnitude per round", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)

    # 2b: effective rank of ΔW1/ΔE
    ax = axs[1]
    for lab, key, col in [("LLM only", "rounds_init", BLUE), ("Num → LLM", "rounds_post", ORANGE)]:
        by_r = agg[key]["by_round"]
        pts = [(r["round"], r["eff_rank"]["mean"]) for r in by_r if r["eff_rank"]["mean"] is not None]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="s", ms=4, lw=1.8, color=col, label=lab)
    ax.set_xlabel("editing round k")
    ax.set_ylabel("effective rank exp(H)")
    ax.set_title("Effective rank of ΔW1 / ΔE", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)

    # 2c: unit norms + lexicon survival
    ax = axs[2]
    conds = [("θ0", "theta0"), ("LLM only", "llm_only"), ("Num only", "num_only"), ("LLM→Num", "llm_then_num")]
    x = np.arange(len(conds))
    top2_m = [agg["unit_norms"][c]["top2_mean"]["mean"] for _, c in conds]
    rest_m = [agg["unit_norms"][c]["rest_mean"]["mean"] or 0.0 for _, c in conds]
    ax.bar(x - 0.18, top2_m, width=0.35, color=BLUE, label="top-2 LLM units")
    ax.bar(x + 0.18, rest_m, width=0.35, color=AQUA, label="remaining units")
    ax.set_xticks(x, [lab for lab, _ in conds], fontsize=8, rotation=15)
    ax.set_ylim(0, max(top2_m) * 1.18)
    ax.set_ylabel("mean unit L2 norm")
    ls = agg["lexicon_survival"]
    t2c = ls["top2_cos_mean"]["mean"]
    rec = ls["rest_cos_mean"]["mean"]
    sub = (f"survival cos: top-2={t2c:.2f}, rest={rec:.2f}" if t2c is not None and rec is not None else "")
    ax.set_title(f"Unit norms ({sub})", loc="left", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    p2 = outdir / "traj_norms_rank_survival.png"
    fig.savefig(p2)
    plt.close(fig)
    written.append(p2)

    # Fig 3: Four-axis budget convergence curves (on eval_sp)
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 7.2))
    # Collect mean curves across seeds
    ng_curves = [primary["per_seed"][s]["adamw_num_only_curve"] for s in skeys]
    l2n_curves = [primary["per_seed"][s]["adamw_llm_then_num_curve"] for s in skeys]
    r_init_all = [primary["per_seed"][s]["rounds_init"] for s in skeys]
    r_post_all = [primary["per_seed"][s]["rounds_post"] for s in skeys]

    ng_fwd = np.mean([[pt["fwd_equiv"] for pt in c] for c in ng_curves], axis=0)
    ng_wall = np.mean([[pt["wall_s"] for pt in c] for c in ng_curves], axis=0)
    ng_acc = np.mean([[pt["eval"][eval_sp]["acc"] for pt in c] for c in ng_curves], axis=0)

    l2n_fwd = np.mean([[pt["fwd_equiv"] for pt in c] for c in l2n_curves], axis=0)
    l2n_wall = np.mean([[pt["wall_s"] for pt in c] for c in l2n_curves], axis=0)
    l2n_acc = np.mean([[pt["eval"][eval_sp]["acc"] for pt in c] for c in l2n_curves], axis=0)

    llm_fwd = np.mean([[r["budget"]["cum_fwd_equiv"] for r in rs] for rs in r_init_all], axis=0)
    llm_tok = np.mean([[r["budget"]["cum_output_tokens"] for r in rs] for rs in r_init_all], axis=0)
    llm_usd = np.mean([[r["budget"]["cum_cost_usd"] for r in rs] for rs in r_init_all], axis=0)
    llm_wall = np.mean([[r["budget"]["cum_wall_s"] for r in rs] for rs in r_init_all], axis=0)
    llm_acc = np.mean([[r["eval"][eval_sp]["acc"] for r in rs] for rs in r_init_all], axis=0)

    base_fwd = ng_fwd[-1]
    base_wall = ng_wall[-1]
    n2l_fwd = base_fwd + np.mean([[r["budget"]["cum_fwd_equiv"] for r in rs] for rs in r_post_all], axis=0)
    n2l_tok = np.mean([[r["budget"]["cum_output_tokens"] for r in rs] for rs in r_post_all], axis=0)
    n2l_usd = np.mean([[r["budget"]["cum_cost_usd"] for r in rs] for rs in r_post_all], axis=0)
    n2l_wall = base_wall + np.mean([[r["budget"]["cum_wall_s"] for r in rs] for rs in r_post_all], axis=0)
    n2l_acc = np.mean([[r["eval"][eval_sp]["acc"] for r in rs] for rs in r_post_all], axis=0)

    # Panel (a): Target FLOPs / fwd-equiv
    ax = axs[0, 0]
    ax.plot(np.maximum(1, ng_fwd), ng_acc, color=ORANGE, lw=1.8, label="Num only (AdamW)")
    ax.plot(llm_fwd, llm_acc, color=AQUA, lw=1.8, marker="o", ms=3.5, label="LLM only")
    ax.plot(l2n_fwd, l2n_acc, color=BLUE, lw=2.0, label="LLM → Num")
    ax.plot(n2l_fwd, n2l_acc, color=PURPLE, lw=1.8, marker="s", ms=3.5, label="Num → LLM")
    ax.set_xscale("log")
    ax.set_xlabel("target forward-example equivalents (1× fwd, 3× fwd+bwd)")
    ax.set_ylabel(f"{eval_sp} accuracy")
    ax.set_title("(a) Target FLOPs / forward equivalents", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    # Panel (b): Editor output+thinking tokens
    ax = axs[0, 1]
    ax.plot(llm_tok, llm_acc, color=AQUA, lw=1.8, marker="o", ms=3.5, label="LLM only")
    ax.plot(n2l_tok, n2l_acc, color=PURPLE, lw=1.8, marker="s", ms=3.5, label="Num → LLM")
    ax.axhline(ng_acc[-1], color=ORANGE, ls="--", lw=1.2, label=f"Num only ({ng_acc[-1]:.3f}, 0 tok)")
    ax.scatter([llm_tok[-1]], [l2n_acc[-1]], color=BLUE, s=55, zorder=5, label=f"LLM → Num ({l2n_acc[-1]:.3f})")
    ax.set_xlabel("cumulative editor output + thinking tokens")
    ax.set_ylabel(f"{eval_sp} accuracy")
    ax.set_title("(b) Editor output + thinking tokens", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    # Panel (c): Cumulative USD + iso-cost slices
    ax = axs[1, 0]
    ax.plot(llm_usd, llm_acc, color=AQUA, lw=1.8, marker="o", ms=3.5, label="LLM only")
    ax.plot(n2l_usd, n2l_acc, color=PURPLE, lw=1.8, marker="s", ms=3.5, label="Num → LLM")
    ax.axhline(ng_acc[-1], color=ORANGE, ls="--", lw=1.2, label=f"Num only ($0)")
    ax.scatter([llm_usd[-1]], [l2n_acc[-1]], color=BLUE, s=55, zorder=5, label=f"LLM → Num ({l2n_acc[-1]:.3f})")
    for cap in ISO_COSTS_USD:
        ax.axvline(cap, color=AXIS, ls=":", lw=1.1)
        ax.text(cap + 0.02, ax.get_ylim()[0] + 0.005, f"${cap:.2f}", fontsize=7.5, color=INK2)
    ax.set_xlabel("cumulative USD")
    ax.set_ylabel(f"{eval_sp} accuracy")
    ax.set_title("(c) Cumulative USD (with USD 0.50 / 1.00 slices)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    # Panel (d): Wall-clock seconds + early-stopped AdamW control
    ax = axs[1, 1]
    ax.plot(np.maximum(1e-3, ng_wall), ng_acc, color=ORANGE, lw=1.8, label="Num only (G=1000)")
    ax.plot(llm_wall, llm_acc, color=AQUA, lw=1.8, marker="o", ms=3.5, label="LLM only")
    ax.plot(l2n_wall, l2n_acc, color=BLUE, lw=2.0, label="LLM → Num")
    ax.plot(n2l_wall, n2l_acc, color=PURPLE, lw=1.8, marker="s", ms=3.5, label="Num → LLM")
    es_ce = agg["early_stop_wallclock"]["from_theta0"]["best_dev_ce"]
    es_un = agg["early_stop_wallclock"]["from_num_only"]["unstopped_final"]
    ax.scatter([max(1e-3, es_ce["wall_s"]["mean"])], [es_ce[f"{eval_sp}_acc"]["mean"]],
               color=YELLOW, marker="^", s=70, edgecolor=INK, zorder=5,
               label=f"Early-stop AdamW ({es_ce[f'{eval_sp}_acc']['mean']:.3f})")
    ax.scatter([max(1e-3, es_un["wall_s"]["mean"])], [es_un[f"{eval_sp}_acc"]["mean"]],
               color="#c0392b", marker="X", s=65, zorder=5,
               label=f"50k unstopped AdamW ({es_un[f'{eval_sp}_acc']['mean']:.3f})")
    ax.set_xscale("log")
    ax.set_xlabel("wall-clock seconds (log scale)")
    ax.set_ylabel(f"{eval_sp} accuracy")
    ax.set_title("(d) Wall-clock time & early-stopped AdamW control", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")

    fig.suptitle(f"Four-axis compute convergence ({primary['name']}, {eval_sp} accuracy)",
                 x=0.01, ha="left", fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p3 = outdir / "budget_four_axes.png"
    fig.savefig(p3)
    plt.close(fig)
    written.append(p3)

    # Fig 4: Paired McNemar discordant counts per seed
    mc = agg["mcnemar"][eval_sp]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    x = np.arange(len(skeys))
    bs = [mc["per_seed"][s]["b"] for s in skeys]
    cs = [mc["per_seed"][s]["c"] for s in skeys]
    ax.bar(x - 0.18, cs, width=0.35, color=BLUE, label="c: LLM→Num✓, Num✗ (gained)")
    ax.bar(x + 0.18, bs, width=0.35, color=ORANGE, label="b: LLM→Num✗, Num✓ (lost)")
    for i, (b_v, c_v) in enumerate(zip(bs, cs)):
        ax.text(i, max(b_v, c_v) + 4, f"+{c_v - b_v}" if c_v >= b_v else f"{c_v - b_v}",
                ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, [f"seed {s}" for s in skeys])
    ax.set_ylim(0, max(max(bs), max(cs), 1) * 1.25)
    ax.set_ylabel("discordant sentences")
    ax.set_title(f"Paired McNemar discordant counts ({eval_sp}; pooled c={mc['c_sum']}, b={mc['b_sum']}, "
                 f"exact p={mc['exact_p_pooled']:.2e})", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    p4 = outdir / "mcnemar_test.png"
    fig.savefig(p4)
    plt.close(fig)
    written.append(p4)

    if len(results) > 1:
        fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
        for res, col in zip(results, [BLUE, ORANGE, AQUA, YELLOW, PURPLE, "#c0392b", "#16a085", "#8e44ad"]):
            r_agg = res["aggregate"]
            km = str(min(ps["K_matched"] for ps in res["per_seed"].values()))
            by_r = r_agg["rounds_init"]["by_round"]
            k_idx = min(int(km) - 1, len(by_r) - 1)
            usd_k = by_r[k_idx]["cum_cost_usd"]["mean"] or 0.0
            tok_k = by_r[k_idx]["cum_output_tokens"]["mean"] or 0.0
            l2n_acc_k = r_agg["iso_rounds"][km]["llm_then_num"]["dev_acc"]["mean"]
            axs[0].scatter([usd_k], [l2n_acc_k], color=col, s=65, label=f"{res['name']} (K={km})")
            axs[1].scatter([tok_k], [l2n_acc_k], color=col, s=65, label=f"{res['name']} (K={km})")
        axs[0].set_xlabel("LLM→Num editing USD (at matched K)")
        axs[0].set_ylabel("dev accuracy (LLM→Num)")
        axs[0].set_title("Cross-run Pareto: USD", loc="left", fontsize=10)
        axs[1].set_xlabel("editor output + thinking tokens (at matched K)")
        axs[1].set_title("Cross-run Pareto: tokens", loc="left", fontsize=10)
        axs[1].legend(frameon=False, fontsize=7.5, loc="lower right")
        p5 = outdir / "pareto_cross_runs.png"
        fig.savefig(p5)
        plt.close(fig)
        written.append(p5)

    return written


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="auto-discover all completed study and extension folders")
    ap.add_argument("--targets", nargs="+", default=None, help="explicit result folders to analyze")
    ap.add_argument("--outdir", type=Path, default=ROOT / "results" / "ext_trajectories")
    ap.add_argument("--no-test", action="store_true", help="skip test split evaluation")
    args = ap.parse_args()

    include_test = not args.no_test
    if include_test and not str(PROTOCOL.get("status", "")).startswith("FROZEN"):
        sys.exit("refusing to touch test data: protocol.json status is not FROZEN")

    targets = discover_targets(args.all, args.targets)
    if not targets:
        sys.exit("no target directories found")

    d = data.load(include_test=include_test)
    results = []
    for folder in targets:
        try:
            r = analyze_folder(folder, d, include_test=include_test)
            if r is not None:
                results.append(r)
        except Exception as e:
            if "replay mismatch" in str(e):
                raise
            print(f"[warn] failed analyzing {folder}: {e!r}", file=sys.stderr)

    if not results:
        sys.exit("no completed runs analyzed")

    args.outdir.mkdir(parents=True, exist_ok=True)
    # Strip raw per-sentence prediction arrays before saving JSON (already aggregated into sentence_level)
    for res in results:
        for ps in res["per_seed"].values():
            ps.get("mcnemar", {}).pop("test_preds", None)
    json.dump({"include_test": include_test, "runs": results},
              open(args.outdir / "summary.json", "w"), indent=1, default=float)
    tables = write_tables(results, args.outdir, include_test=include_test)
    figs = make_figures(results, args.outdir, include_test=include_test)
    print(tables)
    print("Wrote:", args.outdir / "summary.json", args.outdir / "tables.md", *[str(f) for f in figs])


if __name__ == "__main__":
    main()
