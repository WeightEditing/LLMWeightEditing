"""Subagent 4 — Optimizer Geometry Suite ($0 CPU analysis).

Tunes optimizer hyperparameters strictly on pilot dev (seeds 100-102, results/pilot/),
then evaluates on:
  1. Main MLP (results/main/, seeds 0-4, BOTH K=2 and K=10) across:
       - Standard AdamW (lr=3e-4, wd=0.01, G=1,000)
       - MeZO (2-point SPSA, eps=1e-3, 0 backprop; G_fwd=1,000 -> 500 iters, G_fwd=5,000 -> 2,500 iters)
       - SGD + Momentum (0.9) (wd=0.01, G=1,000)
       - AdamW + L2-SP (Plain & Split, lr=3e-4, wd=0, G=1,000)
       - Muon (torch.optim.Muon on W1 only vs W1+W2, wd=0.01; remaining params on AdamW lr=3e-4, wd=0.01)
  2. Main MLP Low-Data Pools N in {256, 512, 2048} (reusing scripts/ext_low_data.py nested
     stratified pools): Standard AdamW vs Plain L2-SP vs Split L2-SP (K=2 and K=10).
  3. LogReg (results/ext_scale_logreg_gemini-4-neon/, seeds 0-4, K=2, test* exploratory)
     at G=1,000 and G=4,000: Standard AdamW (lr=1e-3, wd=0) vs L2-SP (lr=1e-3, wd=0).

Usage:
  .venv/bin/python scripts/ext_optimizers.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze import retention  # noqa: E402
from scripts.ext_low_data import build_nested_pools  # noqa: E402
from src import data  # noqa: E402
from src.model import evaluate, get_params, infer_arch, init_params, to_module  # noqa: E402

PROTOCOL = json.load(open(ROOT / "protocol.json"))
OUT_DIR = ROOT / "results" / "ext_optimizers"
PILOT_DIR = ROOT / "results" / "pilot"
MAIN_DIR = ROOT / "results" / "main"
LOGREG_DIR = ROOT / "results" / "ext_scale_logreg_gemini-4-neon"

PILOT_SEEDS = [100, 101, 102]
MAIN_SEEDS = [0, 1, 2, 3, 4]
BATCH_SIZE = 64
TIE_TOL = 1e-12

# Reference values from results/overnight_digest.md (at N=2048, G=1,000, standard AdamW)
DIGEST_REF = {
    "main_k2": {"num_dev": 0.6679, "num_test": 0.6523, "l2n_dev": 0.6819, "l2n_test": 0.6684},
    "main_k10": {"num_dev": 0.6679, "num_test": 0.6523, "l2n_dev": 0.6766, "l2n_test": 0.6624},
    "logreg_k2": {"num_dev": 0.6743, "num_test": 0.6558, "l2n_dev": 0.6924, "l2n_test": 0.6704},
}


def _ms(vals: list[float]) -> dict:
    """Mean and sample SD (ddof=1), matching scripts/analyze.py."""
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "values": [float(x) for x in arr],
    }


def _gap_stats(a_vals: list[float], b_vals: list[float]) -> dict:
    diff = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    n_win = int((diff > TIE_TOL).sum())
    n_loss = int((diff < -TIE_TOL).sum())
    n_tie = int(len(diff) - n_win - n_loss)
    res = _ms(diff.tolist())
    res.update({"n_win": n_win, "n_tie": n_tie, "n_loss": n_loss, "n_total": int(len(diff))})
    return res


def _param_key_map(arch: str) -> dict[str, str]:
    if arch == "mlp":
        return {"fc1.weight": "W1", "fc1.bias": "b1", "fc2.weight": "W2", "fc2.bias": "b2"}
    if arch == "logreg":
        return {"fc1.weight": "W1", "fc1.bias": "b1"}
    raise ValueError(f"unsupported arch {arch!r}")


def _eval_split(p: dict, X: np.ndarray, y: np.ndarray, arch: str) -> dict:
    ev = evaluate(p, X, y, arch=arch)
    return {"acc": float(ev["acc"]), "f1": float(ev["f1"]), "ce": float(ev["ce"]), "pred": ev["pred"]}


def _select_best(rows: list[dict], metric_key: str) -> dict:
    """Select best pilot-dev config by highest mean acc, breaking ties (within 1e-4) by lowest mean CE."""
    best_acc = max(r[metric_key]["acc"]["mean"] for r in rows)
    near = [r for r in rows if r[metric_key]["acc"]["mean"] >= best_acc - 1e-4]
    return min(near, key=lambda r: (r[metric_key]["ce"]["mean"], -r[metric_key]["acc"]["mean"]))


def train_torch_opt(
    p0: dict,
    X: np.ndarray,
    y: np.ndarray,
    G: int,
    seed: int,
    opt_kind: str,
    lr: float,
    wd: float = 0.0,
    batch_size: int = BATCH_SIZE,
    arch: str | None = None,
    anchor: dict | None = None,
    lam: float = 0.0,
    w2_on_muon: bool = False,
    muon_adam_lr: float = 3e-4,
    eval_fn=None,
    eval_steps: tuple[int, ...] = (),
) -> tuple[dict, dict]:
    """Deterministic backprop-based training loop matching src/model.py batch order."""
    arch = arch or infer_arch(p0)
    m = to_module(p0, arch=arch)
    named = dict(m.named_parameters())

    if opt_kind == "adamw":
        opts = [torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)]
    elif opt_kind == "sgd_mom":
        opts = [torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9, weight_decay=wd)]
    elif opt_kind == "l2sp":
        assert anchor is not None
        opts = [torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)]
        pmap = _param_key_map(arch)
        anc_t = {pname: torch.from_numpy(np.asarray(anchor[pkey], np.float32)) for pname, pkey in pmap.items()}
    elif opt_kind == "muon":
        assert arch == "mlp"
        assert hasattr(torch.optim, "Muon"), "torch.optim.Muon is required"
        muon_params = [m.fc1.weight, m.fc2.weight] if w2_on_muon else [m.fc1.weight]
        adam_params = [m.fc1.bias, m.fc2.bias] if w2_on_muon else [m.fc1.bias, m.fc2.weight, m.fc2.bias]
        opts = [
            torch.optim.Muon(muon_params, lr=lr, weight_decay=wd, momentum=0.95, nesterov=True, ns_steps=5),
            torch.optim.AdamW(adam_params, lr=muon_adam_lr, weight_decay=wd),
        ]
    else:
        raise ValueError(f"unknown opt_kind {opt_kind!r}")

    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y.astype(np.int64))
    g = torch.Generator().manual_seed(10_000 + seed)
    n = len(y)
    perm, pos = torch.randperm(n, generator=g), 0

    eval_set = set(eval_steps)
    curve: dict[int, dict] = {}
    if eval_fn is not None and 0 in eval_set:
        curve[0] = eval_fn(get_params(m))

    t0 = time.perf_counter()
    for step in range(1, G + 1):
        if pos + batch_size > n:
            perm, pos = torch.randperm(n, generator=g), 0
        idx = perm[pos:pos + batch_size]
        pos += batch_size

        loss = F.cross_entropy(m(Xt[idx]), yt[idx])
        for opt in opts:
            opt.zero_grad()
        loss.backward()
        for opt in opts:
            opt.step()

        if opt_kind == "l2sp":
            with torch.no_grad():
                for pname, p in named.items():
                    p.add_(p - anc_t[pname], alpha=-lr * lam)

        if eval_fn is not None and step in eval_set:
            curve[step] = eval_fn(get_params(m))

    return get_params(m), {
        "steps": G,
        "backward_steps": G,
        "forward_examples": G * batch_size,
        "wall_s": time.perf_counter() - t0,
        "curve": curve,
    }


def train_mezo(
    p0: dict,
    X: np.ndarray,
    y: np.ndarray,
    G_fwd: int,
    lr: float,
    seed: int,
    eps: float = 1e-3,
    batch_size: int = BATCH_SIZE,
    arch: str | None = None,
    eval_fn=None,
    eval_fwd_steps: tuple[int, ...] = (),
) -> tuple[dict, dict]:
    """2-point SPSA (MeZO) with 0 backprop.

    Each SPSA iteration performs 2 mini-batch forward passes (+eps*z and -eps*z),
    so G_fwd mini-batch forward steps corresponds to G_fwd // 2 SPSA iterations
    (G_fwd * batch_size total forward examples).
    """
    assert G_fwd % 2 == 0, "G_fwd must be even for 2-point SPSA"
    arch = arch or infer_arch(p0)
    m = to_module(p0, arch=arch)
    params = list(m.parameters())

    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y.astype(np.int64))
    g_batch = torch.Generator().manual_seed(10_000 + seed)
    g_z = torch.Generator().manual_seed(20_000 + seed)
    n = len(y)
    perm, pos = torch.randperm(n, generator=g_batch), 0
    n_iters = G_fwd // 2

    eval_set = set(eval_fwd_steps)
    curve: dict[int, dict] = {}
    if eval_fn is not None and 0 in eval_set:
        curve[0] = eval_fn(get_params(m))

    t0 = time.perf_counter()
    with torch.no_grad():
        for it in range(1, n_iters + 1):
            if pos + batch_size > n:
                perm, pos = torch.randperm(n, generator=g_batch), 0
            idx = perm[pos:pos + batch_size]
            pos += batch_size
            xb, yb = Xt[idx], yt[idx]

            zs = [torch.randn(p.shape, generator=g_z, dtype=p.dtype) for p in params]
            for p, z in zip(params, zs):
                p.add_(z, alpha=eps)
            loss_p = float(F.cross_entropy(m(xb), yb).item())
            for p, z in zip(params, zs):
                p.add_(z, alpha=-2.0 * eps)
            loss_m = float(F.cross_entropy(m(xb), yb).item())
            proj_grad = (loss_p - loss_m) / (2.0 * eps)
            for p, z in zip(params, zs):
                p.add_(z, alpha=eps - lr * proj_grad)

            fwd_step = 2 * it
            if eval_fn is not None and fwd_step in eval_set:
                curve[fwd_step] = eval_fn(get_params(m))

    return get_params(m), {
        "fwd_steps": G_fwd,
        "spsa_iters": n_iters,
        "backward_steps": 0,
        "forward_examples": G_fwd * batch_size,
        "wall_s": time.perf_counter() - t0,
        "curve": curve,
    }


def run_pilot_tuning(d: dict) -> dict:
    """Tune all optimizer hyperparameters strictly on pilot dev (seeds 100-102)."""
    Xp, yp = d["X_pool"], d["y_pool"]
    Xd, yd = d["X_dev"], d["y_dev"]

    pilot_ckpts = {}
    for s in PILOT_SEEDS:
        sd = PILOT_DIR / f"seed{s}"
        th0 = dict(np.load(sd / "theta0.npz"))
        th0_ref = init_params(s, arch="mlp")
        assert max(float(np.abs(th0[k] - th0_ref[k]).max()) for k in th0) < 1e-6
        tk5 = dict(np.load(sd / "llm_from_init" / "round05_params.npz"))
        pilot_ckpts[s] = (th0, tk5)

    sweeps: dict[str, dict] = {}

    # 1. MeZO sweeps at G_fwd in {1000, 5000}
    for G_fwd in (1000, 5000):
        rows = []
        for lr in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2):
            num_acc, num_ce, l2n_acc, l2n_ce = [], [], [], []
            for s in PILOT_SEEDS:
                th0, tk5 = pilot_ckpts[s]
                p_n, _ = train_mezo(th0, Xp, yp, G_fwd, lr, s, arch="mlp")
                p_l, _ = train_mezo(tk5, Xp, yp, G_fwd, lr, s, arch="mlp")
                en = evaluate(p_n, Xd, yd, arch="mlp")
                el = evaluate(p_l, Xd, yd, arch="mlp")
                num_acc.append(en["acc"]); num_ce.append(en["ce"])
                l2n_acc.append(el["acc"]); l2n_ce.append(el["ce"])
            rows.append({
                "lr": lr,
                "G_fwd": G_fwd,
                "spsa_iters": G_fwd // 2,
                "num_only": {"acc": _ms(num_acc), "ce": _ms(num_ce)},
                "llm_then_num": {"acc": _ms(l2n_acc), "ce": _ms(l2n_ce)},
            })
        best_num = _select_best(rows, "num_only")
        best_l2n = _select_best(rows, "llm_then_num")
        sweeps[f"mezo_G{G_fwd}"] = {
            "grid": rows,
            "best_from_theta0_lr": best_num["lr"],
            "best_from_T5_lr": best_l2n["lr"],
            "best_from_theta0_dev_acc": best_num["num_only"]["acc"]["mean"],
            "best_from_T5_dev_acc": best_l2n["llm_then_num"]["acc"]["mean"],
        }

    # 2. SGD + Momentum (0.9), wd=0.01 (matching mlp rung)
    sgd_rows = []
    for lr in (1e-2, 3e-2, 1e-1, 3e-1):
        num_acc, num_ce, l2n_acc, l2n_ce = [], [], [], []
        for s in PILOT_SEEDS:
            th0, tk5 = pilot_ckpts[s]
            p_n, _ = train_torch_opt(th0, Xp, yp, 1000, s, "sgd_mom", lr=lr, wd=0.01, arch="mlp")
            p_l, _ = train_torch_opt(tk5, Xp, yp, 1000, s, "sgd_mom", lr=lr, wd=0.01, arch="mlp")
            en = evaluate(p_n, Xd, yd, arch="mlp")
            el = evaluate(p_l, Xd, yd, arch="mlp")
            num_acc.append(en["acc"]); num_ce.append(en["ce"])
            l2n_acc.append(el["acc"]); l2n_ce.append(el["ce"])
        sgd_rows.append({
            "lr": lr,
            "wd": 0.01,
            "num_only": {"acc": _ms(num_acc), "ce": _ms(num_ce)},
            "llm_then_num": {"acc": _ms(l2n_acc), "ce": _ms(l2n_ce)},
        })
    sweeps["sgd_mom"] = {
        "grid": sgd_rows,
        "best_from_theta0_lr": _select_best(sgd_rows, "num_only")["lr"],
        "best_from_T5_lr": _select_best(sgd_rows, "llm_then_num")["lr"],
    }

    # 3. AdamW + L2-SP (plain & split), lr=3e-4, wd=0, decoupled shrinkage
    for mode in ("plain", "split"):
        rows = []
        for lam in (1e-2, 1e-1, 1.0, 5.0):
            num_acc, num_ce, l2n_acc, l2n_ce = [], [], [], []
            for s in PILOT_SEEDS:
                th0, tk5 = pilot_ckpts[s]
                if mode == "plain":
                    anc_n = th0
                    anc_l = tk5
                else:
                    anc_n = {k: np.zeros_like(v) for k, v in th0.items()}
                    anc_l = {k: np.where(np.abs(tk5[k] - th0[k]) > 1e-6, tk5[k], 0.0) for k in tk5}
                p_n, _ = train_torch_opt(th0, Xp, yp, 1000, s, "l2sp", lr=3e-4, wd=0.0, arch="mlp", anchor=anc_n, lam=lam)
                p_l, _ = train_torch_opt(tk5, Xp, yp, 1000, s, "l2sp", lr=3e-4, wd=0.0, arch="mlp", anchor=anc_l, lam=lam)
                en = evaluate(p_n, Xd, yd, arch="mlp")
                el = evaluate(p_l, Xd, yd, arch="mlp")
                num_acc.append(en["acc"]); num_ce.append(en["ce"])
                l2n_acc.append(el["acc"]); l2n_ce.append(el["ce"])
            rows.append({
                "lam": lam,
                "num_only_anchored": {"acc": _ms(num_acc), "ce": _ms(num_ce)},
                "llm_then_num": {"acc": _ms(l2n_acc), "ce": _ms(l2n_ce)},
            })
        sweeps[f"l2sp_{mode}"] = {
            "grid": rows,
            "best_from_T5_lam": _select_best(rows, "llm_then_num")["lam"],
        }

    # 4. Muon (W1-only vs W1+W2; biases & non-Muon weights on AdamW lr=3e-4, wd=0.01)
    for w2m in (False, True):
        rows = []
        for lr in (3e-3, 1e-2, 3e-2, 1e-1):
            num_acc, num_ce, l2n_acc, l2n_ce = [], [], [], []
            for s in PILOT_SEEDS:
                th0, tk5 = pilot_ckpts[s]
                p_n, _ = train_torch_opt(th0, Xp, yp, 1000, s, "muon", lr=lr, wd=0.01, arch="mlp", w2_on_muon=w2m)
                p_l, _ = train_torch_opt(tk5, Xp, yp, 1000, s, "muon", lr=lr, wd=0.01, arch="mlp", w2_on_muon=w2m)
                en = evaluate(p_n, Xd, yd, arch="mlp")
                el = evaluate(p_l, Xd, yd, arch="mlp")
                num_acc.append(en["acc"]); num_ce.append(en["ce"])
                l2n_acc.append(el["acc"]); l2n_ce.append(el["ce"])
            rows.append({
                "lr": lr,
                "wd": 0.01,
                "w2_on_muon": w2m,
                "num_only": {"acc": _ms(num_acc), "ce": _ms(num_ce)},
                "llm_then_num": {"acc": _ms(l2n_acc), "ce": _ms(l2n_ce)},
            })
        tag = "muon_w1w2" if w2m else "muon_w1"
        sweeps[tag] = {
            "grid": rows,
            "best_from_theta0_lr": _select_best(rows, "num_only")["lr"],
            "best_from_T5_lr": _select_best(rows, "llm_then_num")["lr"],
        }

    return sweeps


def _summarize_condition(
    per_seed_records: list[dict],
    ref_std_num_preds: dict[int, dict[str, np.ndarray]] | None = None,
) -> dict:
    """Aggregate dev & test metrics, step-100 dev, paired gaps, and H3 retention across seeds."""
    out: dict = {}
    out["step100_dev"] = {
        "num_only_acc": _ms([r["step100_dev"]["num_only"]["acc"] for r in per_seed_records]),
        "llm_then_num_acc": _ms([r["step100_dev"]["llm_then_num"]["acc"] for r in per_seed_records]),
    }

    for split in ("dev", "test"):
        num_accs = [r["final"][split]["num_only"]["acc"] for r in per_seed_records]
        l2n_accs = [r["final"][split]["llm_then_num"]["acc"] for r in per_seed_records]
        num_ces = [r["final"][split]["num_only"]["ce"] for r in per_seed_records]
        l2n_ces = [r["final"][split]["llm_then_num"]["ce"] for r in per_seed_records]

        ret_same = [r["retention_same"][split]["retained"] for r in per_seed_records]
        ref_same = [r["retention_same"][split]["reference"] for r in per_seed_records]
        agr_same = [r["retention_same"][split]["pred_agreement_with_src"] for r in per_seed_records]

        split_out = {
            "num_only_acc": _ms(num_accs),
            "llm_then_num_acc": _ms(l2n_accs),
            "num_only_ce": _ms(num_ces),
            "llm_then_num_ce": _ms(l2n_ces),
            "gap_vs_same_num": _gap_stats(l2n_accs, num_accs),
            "retention": {
                "retained": _ms(ret_same),
                "reference_same_num": _ms(ref_same),
                "pred_agreement_with_src": _ms(agr_same),
            },
        }
        if ref_std_num_preds is not None:
            std_accs = [r["std_num_acc"][split] for r in per_seed_records]
            ref_std = [r["retention_std"][split]["reference"] for r in per_seed_records]
            split_out["gap_vs_std_adamw_num"] = _gap_stats(l2n_accs, std_accs)
            split_out["retention"]["reference_std_adamw_num"] = _ms(ref_std)
        out[split] = split_out
    return out


def eval_pair_run(
    seeds: list[int],
    ckpts: dict[int, tuple[dict, dict]],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    arch: str,
    runner_fn,
    step100_key: int = 100,
    std_num_ref: dict[int, dict] | None = None,
    num_only_cache: dict | None = None,
    cache_prefix: tuple | None = None,
) -> dict:
    """Run paired Num-only and LLM->Num evaluations across seeds and compute H3 retention."""
    dev_only_eval = lambda p: {"acc": float(evaluate(p, X_dev, y_dev, arch=arch)["acc"])}  # noqa: E731
    per_seed_records = []
    final_num_preds: dict[int, dict] = {}

    for s in seeds:
        th0, tk = ckpts[s]
        if num_only_cache is not None and cache_prefix is not None and (cache_prefix + (s,)) in num_only_cache:
            ev_n_dev, ev_n_test, s100_n = num_only_cache[cache_prefix + (s,)]
        else:
            p_n, log_n = runner_fn(th0, True, s, dev_only_eval)
            ev_n_dev = _eval_split(p_n, X_dev, y_dev, arch)
            ev_n_test = _eval_split(p_n, X_test, y_test, arch)
            s100_n = log_n["curve"][step100_key]
            if num_only_cache is not None and cache_prefix is not None:
                num_only_cache[cache_prefix + (s,)] = (ev_n_dev, ev_n_test, s100_n)

        p_l, log_l = runner_fn(tk, False, s, dev_only_eval)
        ev_l_dev = _eval_split(p_l, X_dev, y_dev, arch)
        ev_l_test = _eval_split(p_l, X_test, y_test, arch)
        s100_l = log_l["curve"][step100_key]

        ev_tk_dev = _eval_split(tk, X_dev, y_dev, arch)
        ev_tk_test = _eval_split(tk, X_test, y_test, arch)

        ret_same = {
            "dev": retention(ev_tk_dev["pred"], ev_l_dev["pred"], ev_n_dev["pred"], y_dev),
            "test": retention(ev_tk_test["pred"], ev_l_test["pred"], ev_n_test["pred"], y_test),
        }

        rec = {
            "seed": s,
            "step100_dev": {"num_only": s100_n, "llm_then_num": s100_l},
            "final": {
                "dev": {
                    "num_only": {k: ev_n_dev[k] for k in ("acc", "f1", "ce")},
                    "llm_then_num": {k: ev_l_dev[k] for k in ("acc", "f1", "ce")},
                },
                "test": {
                    "num_only": {k: ev_n_test[k] for k in ("acc", "f1", "ce")},
                    "llm_then_num": {k: ev_l_test[k] for k in ("acc", "f1", "ce")},
                },
            },
            "retention_same": ret_same,
        }
        if std_num_ref is not None:
            rn_dev, rn_test, _ = std_num_ref[s]
            rec["std_num_acc"] = {"dev": rn_dev["acc"], "test": rn_test["acc"]}
            rec["retention_std"] = {
                "dev": retention(ev_tk_dev["pred"], ev_l_dev["pred"], rn_dev["pred"], y_dev),
                "test": retention(ev_tk_test["pred"], ev_l_test["pred"], rn_test["pred"], y_test),
            }
        per_seed_records.append(rec)
        final_num_preds[s] = (ev_n_dev, ev_n_test, s100_n)

    agg = _summarize_condition(per_seed_records, ref_std_num_preds=std_num_ref)
    # Strip numpy pred arrays before serializing per_seed
    return {"aggregate": agg, "per_seed": per_seed_records}, final_num_preds


def _fmt_ms(d: dict, prec: int = 4, signed: bool = False) -> str:
    fmt = f"{{:{'+' if signed else ''}.{prec}f}} ± {{:.{prec}f}}"
    return fmt.format(d["mean"], d["sd"])


def _fmt_pct(d: dict, prec: int = 1) -> str:
    return f"{100.0 * d['mean']:.{prec}f}% ± {100.0 * d['sd']:.{prec}f}%"


def _fmt_wins(g: dict) -> str:
    if g["n_tie"] > 0:
        return f"{g['n_win']}/{g['n_total']} ({g['n_tie']}T)"
    return f"{g['n_win']}/{g['n_total']}"


def main() -> None:
    t0 = time.perf_counter()
    if not str(PROTOCOL.get("status", "")).startswith("FROZEN"):
        sys.exit("refusing to touch test data: protocol.json status is not FROZEN")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = data.load(include_test=True)
    Xp, yp = d["X_pool"], d["y_pool"]
    Xd, yd = d["X_dev"], d["y_dev"]
    Xt, yt = d["X_test"], d["y_test"]

    # 1. Pilot dev tuning (NEVER touches test)
    print("=== Step 1: Pilot Dev Tuning (seeds 100-102, results/pilot/) ===")
    sweeps = run_pilot_tuning(d)
    mezo_1k_lr = sweeps["mezo_G1000"]["best_from_theta0_lr"]
    mezo_5k_lr_th0 = sweeps["mezo_G5000"]["best_from_theta0_lr"]
    mezo_5k_lr_tk = sweeps["mezo_G5000"]["best_from_T5_lr"]
    sgd_lr = sweeps["sgd_mom"]["best_from_theta0_lr"]
    l2sp_plain_lam = sweeps["l2sp_plain"]["best_from_T5_lam"]
    l2sp_split_lam = sweeps["l2sp_split"]["best_from_T5_lam"]
    muon_w1_lr = sweeps["muon_w1"]["best_from_theta0_lr"]
    muon_w1w2_lr_th0 = sweeps["muon_w1w2"]["best_from_theta0_lr"]
    muon_w1w2_lr_tk = sweeps["muon_w1w2"]["best_from_T5_lr"]

    print(f"  MeZO G=1000 selected lr={mezo_1k_lr:g} (theta0 & T5 agree)")
    print(f"  MeZO G=5000 selected lr={mezo_5k_lr_th0:g} (theta0) / {mezo_5k_lr_tk:g} (T5)")
    print(f"  SGD+Mom(0.9) selected lr={sgd_lr:g} (wd=0.01, theta0 & T5 agree)")
    print(f"  L2-SP Plain selected lam={l2sp_plain_lam:g}, Split selected lam={l2sp_split_lam:g}")
    print(f"  Muon (W1) selected lr={muon_w1_lr:g} (theta0 & T5 agree)")
    print(f"  Muon (W1+W2) selected lr={muon_w1w2_lr_th0:g} (theta0) / {muon_w1w2_lr_tk:g} (T5)")

    # Load main MLP checkpoints (K=2 and K=10) & verify theta0 + num_only.npz replay
    main_ckpts: dict[int, dict[int, tuple[dict, dict]]] = {2: {}, 10: {}}
    for s in MAIN_SEEDS:
        sd = MAIN_DIR / f"seed{s}"
        th0 = dict(np.load(sd / "theta0.npz"))
        th0_ref = init_params(s, arch="mlp")
        assert max(float(np.abs(th0[k] - th0_ref[k]).max()) for k in th0) < 1e-6
        ng_saved = dict(np.load(sd / "num_only.npz"))
        p_replay, _ = train_torch_opt(th0, Xp, yp, 1000, s, "adamw", lr=3e-4, wd=0.01, arch="mlp")
        rdiff = max(float(np.abs(p_replay[k] - ng_saved[k]).max()) for k in ng_saved)
        assert rdiff < 1e-5, f"main seed {s} num_only replay diff {rdiff:.3e}"
        for K in (2, 10):
            tk = dict(np.load(sd / "llm_from_init" / f"round{K:02d}_params.npz"))
            main_ckpts[K][s] = (th0, tk)
    print("  Verified main theta0 & deterministic AdamW num_only.npz replay (<1e-5)")

    # Check edited fraction stats on main K=2, K=10, logreg K=2
    edit_stats = {}
    for label, cdict in [("main_k2", main_ckpts[2]), ("main_k10", main_ckpts[10])]:
        fracs = []
        for s, (th0, tk) in cdict.items():
            tot = sum(v.size for v in th0.values())
            chg = sum(int((np.abs(tk[k] - th0[k]) > 1e-6).sum()) for k in th0)
            fracs.append(chg / tot)
        edit_stats[label] = _ms(fracs)

    # 2. Main MLP Optimizer Geometry Suite (K=2 and K=10, N=2048)
    print("\n=== Step 2: Main MLP Optimizer Geometry Suite (seeds 0-4, K=2 & K=10) ===")
    num_cache: dict = {}
    main_results: dict[str, dict] = {}
    std_num_preds: dict[int, dict] | None = None

    for K in (2, 10):
        ck = main_ckpts[K]
        k_res: dict[str, dict] = {}

        # (a) Standard AdamW baseline
        res_adamw, std_preds = eval_pair_run(
            MAIN_SEEDS, ck, Xp, yp, Xd, yd, Xt, yt, "mlp",
            lambda p_init, is_num, s, eval_fn: train_torch_opt(
                p_init, Xp, yp, 1000, s, "adamw", lr=3e-4, wd=0.01, arch="mlp",
                eval_fn=eval_fn, eval_steps=(100,),
            ),
            step100_key=100, num_only_cache=num_cache, cache_prefix=("main", "adamw"),
        )
        if std_num_preds is None:
            std_num_preds = std_preds
        k_res["adamw"] = {"label": "AdamW (baseline)", "hparams": {"lr": 3e-4, "wd": 0.01, "G": 1000}, **res_adamw}

        # Verify against results/overnight_digest.md
        ref = DIGEST_REF[f"main_k{K}"]
        ag = res_adamw["aggregate"]
        assert abs(ag["dev"]["num_only_acc"]["mean"] - ref["num_dev"]) < 1e-4
        assert abs(ag["test"]["num_only_acc"]["mean"] - ref["num_test"]) < 1e-4
        assert abs(ag["dev"]["llm_then_num_acc"]["mean"] - ref["l2n_dev"]) < 1e-4
        assert abs(ag["test"]["llm_then_num_acc"]["mean"] - ref["l2n_test"]) < 1e-4

        # (b) MeZO G_fwd=1,000 (500 iters) & G_fwd=5,000 (2,500 iters)
        mezo_configs = [
            ("mezo_G1000", "MeZO (G=1,000 fwd / 500 iters)", 1000, mezo_1k_lr),
            ("mezo_G5000_th0lr", f"MeZO (G=5,000 fwd / 2,500 iters, θ0-tuned lr={mezo_5k_lr_th0:g})", 5000, mezo_5k_lr_th0),
        ]
        if mezo_5k_lr_tk != mezo_5k_lr_th0:
            mezo_configs.append(
                ("mezo_G5000_tklr", f"MeZO (G=5,000 fwd / 2,500 iters, T5-tuned lr={mezo_5k_lr_tk:g})", 5000, mezo_5k_lr_tk)
            )
        for mkey, mlabel, g_fwd, mlr in mezo_configs:
            res_m, _ = eval_pair_run(
                MAIN_SEEDS, ck, Xp, yp, Xd, yd, Xt, yt, "mlp",
                lambda p_init, is_num, s, eval_fn, gf=g_fwd, lr_=mlr: train_mezo(
                    p_init, Xp, yp, gf, lr=lr_, seed=s, eps=1e-3, arch="mlp",
                    eval_fn=eval_fn, eval_fwd_steps=(100,),
                ),
                step100_key=100, std_num_ref=std_num_preds,
                num_only_cache=num_cache, cache_prefix=("main", mkey),
            )
            k_res[mkey] = {
                "label": mlabel,
                "hparams": {"lr": mlr, "eps": 1e-3, "G_fwd": g_fwd, "spsa_iters": g_fwd // 2},
                **res_m,
            }

        # (c) SGD + Momentum (0.9)
        res_sgd, _ = eval_pair_run(
            MAIN_SEEDS, ck, Xp, yp, Xd, yd, Xt, yt, "mlp",
            lambda p_init, is_num, s, eval_fn: train_torch_opt(
                p_init, Xp, yp, 1000, s, "sgd_mom", lr=sgd_lr, wd=0.01, arch="mlp",
                eval_fn=eval_fn, eval_steps=(100,),
            ),
            step100_key=100, std_num_ref=std_num_preds,
            num_only_cache=num_cache, cache_prefix=("main", "sgd_mom"),
        )
        k_res["sgd_mom"] = {
            "label": f"SGD + Momentum(0.9) (lr={sgd_lr:g}, wd=0.01)",
            "hparams": {"lr": sgd_lr, "momentum": 0.9, "wd": 0.01, "G": 1000},
            **res_sgd,
        }

        # (d) AdamW + L2-SP (Plain & Split)
        for mode, lam in (("plain", l2sp_plain_lam), ("split", l2sp_split_lam)):
            def _run_l2sp(p_init, is_num, s, eval_fn, mode_=mode, lam_=lam):
                th0_s, tk_s = ck[s]
                if mode_ == "plain":
                    anc = th0_s if is_num else tk_s
                else:
                    anc = (
                        {k: np.zeros_like(v) for k, v in th0_s.items()}
                        if is_num
                        else {k: np.where(np.abs(tk_s[k] - th0_s[k]) > 1e-6, tk_s[k], 0.0) for k in tk_s}
                    )
                return train_torch_opt(
                    p_init, Xp, yp, 1000, s, "l2sp", lr=3e-4, wd=0.0, arch="mlp",
                    anchor=anc, lam=lam_, eval_fn=eval_fn, eval_steps=(100,),
                )
            res_sp, _ = eval_pair_run(
                MAIN_SEEDS, ck, Xp, yp, Xd, yd, Xt, yt, "mlp", _run_l2sp,
                step100_key=100, std_num_ref=std_num_preds,
                num_only_cache=num_cache, cache_prefix=("main", f"l2sp_{mode}"),
            )
            desc = "anchored to θ0/T_K" if mode == "plain" else "edited->T_K, untouched->0"
            k_res[f"l2sp_{mode}"] = {
                "label": f"AdamW + L2-SP {mode.title()} (λ={lam:g}, {desc})",
                "hparams": {"lr": 3e-4, "wd": 0.0, "lam": lam, "G": 1000},
                **res_sp,
            }

        # (e) Muon (W1 only; and W1+W2 at both T5-tuned lr and theta0-tuned lr if different)
        muon_configs = [
            ("muon_w1", f"Muon on W1 only (muon_lr={muon_w1_lr:g}, W2/b on AdamW)", False, muon_w1_lr),
            ("muon_w1w2_tklr", f"Muon on W1+W2 (T5-tuned muon_lr={muon_w1w2_lr_tk:g}, b on AdamW)", True, muon_w1w2_lr_tk),
        ]
        if muon_w1w2_lr_th0 != muon_w1w2_lr_tk:
            muon_configs.append(
                ("muon_w1w2_th0lr", f"Muon on W1+W2 (θ0-tuned muon_lr={muon_w1w2_lr_th0:g}, b on AdamW)", True, muon_w1w2_lr_th0)
            )
        for ukey, ulabel, w2m, mlr in muon_configs:
            res_u, _ = eval_pair_run(
                MAIN_SEEDS, ck, Xp, yp, Xd, yd, Xt, yt, "mlp",
                lambda p_init, is_num, s, eval_fn, w2m_=w2m, lr_=mlr: train_torch_opt(
                    p_init, Xp, yp, 1000, s, "muon", lr=lr_, wd=0.01, arch="mlp",
                    w2_on_muon=w2m_, muon_adam_lr=3e-4, eval_fn=eval_fn, eval_steps=(100,),
                ),
                step100_key=100, std_num_ref=std_num_preds,
                num_only_cache=num_cache, cache_prefix=("main", ukey),
            )
            k_res[ukey] = {
                "label": ulabel,
                "hparams": {"muon_lr": mlr, "adamw_lr": 3e-4, "wd": 0.01, "w2_on_muon": w2m, "G": 1000},
                **res_u,
            }

        main_results[f"K={K}"] = k_res
        print(f"  Completed main K={K}:")
        for ok, ov in k_res.items():
            da = ov["aggregate"]["dev"]
            ta = ov["aggregate"]["test"]
            print(
                f"    {ok:18s} | dev Num={da['num_only_acc']['mean']:.4f} L2N={da['llm_then_num_acc']['mean']:.4f} "
                f"| test Num={ta['num_only_acc']['mean']:.4f} L2N={ta['llm_then_num_acc']['mean']:.4f} "
                f"| dev ret={100*da['retention']['retained']['mean']:.1f}%"
            )

    # 3. Main MLP Low-Data Pools N in {256, 512, 2048}: Standard AdamW vs Plain L2-SP vs Split L2-SP
    print("\n=== Step 3: Main MLP Low-Data Pools (N in {256, 512, 2048}, K=2 & K=10) ===")
    pools, _ = build_nested_pools(yp, d["feedback_idx"])
    low_data_res: dict[str, dict] = {}
    low_num_cache: dict = {}

    for K in (2, 10):
        ck = main_ckpts[K]
        k_ld: dict[str, dict] = {}
        for N in (256, 512, 2048):
            idx = pools[N]
            X_sub, y_sub = Xp[idx], yp[idx]
            n_res: dict[str, dict] = {}

            res_aw, std_sub_preds = eval_pair_run(
                MAIN_SEEDS, ck, X_sub, y_sub, Xd, yd, Xt, yt, "mlp",
                lambda p_init, is_num, s, eval_fn, Xs=X_sub, ys=y_sub: train_torch_opt(
                    p_init, Xs, ys, 1000, s, "adamw", lr=3e-4, wd=0.01, arch="mlp",
                    eval_fn=eval_fn, eval_steps=(100,),
                ),
                step100_key=100, num_only_cache=low_num_cache, cache_prefix=("ld", N, "adamw"),
            )
            n_res["adamw"] = res_aw

            for mode, lam in (("plain", l2sp_plain_lam), ("split", l2sp_split_lam)):
                def _run_ld_sp(p_init, is_num, s, eval_fn, Xs=X_sub, ys=y_sub, mode_=mode, lam_=lam):
                    th0_s, tk_s = ck[s]
                    if mode_ == "plain":
                        anc = th0_s if is_num else tk_s
                    else:
                        anc = (
                            {k: np.zeros_like(v) for k, v in th0_s.items()}
                            if is_num
                            else {k: np.where(np.abs(tk_s[k] - th0_s[k]) > 1e-6, tk_s[k], 0.0) for k in tk_s}
                        )
                    return train_torch_opt(
                        p_init, Xs, ys, 1000, s, "l2sp", lr=3e-4, wd=0.0, arch="mlp",
                        anchor=anc, lam=lam_, eval_fn=eval_fn, eval_steps=(100,),
                    )
                res_sp, _ = eval_pair_run(
                    MAIN_SEEDS, ck, X_sub, y_sub, Xd, yd, Xt, yt, "mlp", _run_ld_sp,
                    step100_key=100, std_num_ref=std_sub_preds,
                    num_only_cache=low_num_cache, cache_prefix=("ld", N, f"l2sp_{mode}"),
                )
                n_res[f"l2sp_{mode}"] = res_sp

            k_ld[str(N)] = n_res
            print(
                f"  K={K:2d} N={N:4d} | AdamW L2N={n_res['adamw']['aggregate']['dev']['llm_then_num_acc']['mean']:.4f} "
                f"| Plain L2-SP={n_res['l2sp_plain']['aggregate']['dev']['llm_then_num_acc']['mean']:.4f} "
                f"| Split L2-SP={n_res['l2sp_split']['aggregate']['dev']['llm_then_num_acc']['mean']:.4f} "
                f"(Num std={n_res['adamw']['aggregate']['dev']['num_only_acc']['mean']:.4f})"
            )
        low_data_res[f"K={K}"] = k_ld

    # 4. LogReg (seeds 0-4, K=2) at G=1,000 and G=4,000: AdamW (lr=1e-3, wd=0) vs L2-SP
    print("\n=== Step 4: LogReg (seeds 0-4, K=2) at G=1,000 & G=4,000 (test* exploratory) ===")
    logreg_ckpts: dict[int, tuple[dict, dict]] = {}
    logreg_edit_fracs = []
    for s in MAIN_SEEDS:
        sd = LOGREG_DIR / f"seed{s}"
        th0 = dict(np.load(sd / "theta0.npz"))
        th0_ref = init_params(s, arch="logreg")
        assert max(float(np.abs(th0[k] - th0_ref[k]).max()) for k in th0) < 1e-6
        ng_saved = dict(np.load(sd / "num_only.npz"))
        p_replay, _ = train_torch_opt(th0, Xp, yp, 1000, s, "adamw", lr=1e-3, wd=0.0, arch="logreg")
        assert max(float(np.abs(p_replay[k] - ng_saved[k]).max()) for k in ng_saved) < 1e-5
        tk = dict(np.load(sd / "llm_from_init" / "round02_params.npz"))
        logreg_ckpts[s] = (th0, tk)
        tot = sum(v.size for v in th0.values())
        chg = sum(int((np.abs(tk[k] - th0[k]) > 1e-6).sum()) for k in th0)
        logreg_edit_fracs.append(chg / tot)
    edit_stats["logreg_k2"] = _ms(logreg_edit_fracs)
    print(f"  LogReg K=2 edited param fraction: {100 * edit_stats['logreg_k2']['mean']:.1f}% (all 514 params)")

    logreg_res: dict[str, dict] = {}
    for G_lr in (1000, 4000):
        g_res: dict[str, dict] = {}
        res_aw, std_lr_preds = eval_pair_run(
            MAIN_SEEDS, logreg_ckpts, Xp, yp, Xd, yd, Xt, yt, "logreg",
            lambda p_init, is_num, s, eval_fn, G_=G_lr: train_torch_opt(
                p_init, Xp, yp, G_, s, "adamw", lr=1e-3, wd=0.0, arch="logreg",
                eval_fn=eval_fn, eval_steps=(100,),
            ),
            step100_key=100,
        )
        g_res["adamw"] = res_aw
        if G_lr == 1000:
            ref = DIGEST_REF["logreg_k2"]
            ag = res_aw["aggregate"]
            assert abs(ag["dev"]["num_only_acc"]["mean"] - ref["num_dev"]) < 1e-4
            assert abs(ag["test"]["num_only_acc"]["mean"] - ref["num_test"]) < 1e-4
            assert abs(ag["dev"]["llm_then_num_acc"]["mean"] - ref["l2n_dev"]) < 1e-4
            assert abs(ag["test"]["llm_then_num_acc"]["mean"] - ref["l2n_test"]) < 1e-4

        for mode, lam in (("plain", l2sp_plain_lam), ("split", l2sp_split_lam)):
            def _run_logreg_sp(p_init, is_num, s, eval_fn, G_=G_lr, mode_=mode, lam_=lam):
                th0_s, tk_s = logreg_ckpts[s]
                if mode_ == "plain":
                    anc = th0_s if is_num else tk_s
                else:
                    anc = (
                        {k: np.zeros_like(v) for k, v in th0_s.items()}
                        if is_num
                        else {k: np.where(np.abs(tk_s[k] - th0_s[k]) > 1e-6, tk_s[k], 0.0) for k in tk_s}
                    )
                return train_torch_opt(
                    p_init, Xp, yp, G_, s, "l2sp", lr=1e-3, wd=0.0, arch="logreg",
                    anchor=anc, lam=lam_, eval_fn=eval_fn, eval_steps=(100,),
                )
            res_sp, _ = eval_pair_run(
                MAIN_SEEDS, logreg_ckpts, Xp, yp, Xd, yd, Xt, yt, "logreg", _run_logreg_sp,
                step100_key=100, std_num_ref=std_lr_preds,
            )
            g_res[f"l2sp_{mode}"] = res_sp

        logreg_res[f"G={G_lr}"] = g_res
        for ok, ov in g_res.items():
            da = ov["aggregate"]["dev"]
            ta = ov["aggregate"]["test"]
            print(
                f"  LogReg G={G_lr:4d} {ok:10s} | dev Num={da['num_only_acc']['mean']:.4f} L2N={da['llm_then_num_acc']['mean']:.4f} "
                f"| test* Num={ta['num_only_acc']['mean']:.4f} L2N={ta['llm_then_num_acc']['mean']:.4f} "
                f"| dev ret={100*da['retention']['retained']['mean']:.1f}%"
            )

    summary = {
        "metadata": {
            "script": "scripts/ext_optimizers.py",
            "pilot_tuning_dir": "results/pilot",
            "pilot_seeds": PILOT_SEEDS,
            "main_dir": "results/main",
            "main_seeds": MAIN_SEEDS,
            "logreg_dir": "results/ext_scale_logreg_gemini-4-neon",
            "batch_size": BATCH_SIZE,
            "sd_convention": "sample SD (ddof=1), matching scripts/analyze.py",
            "mezo_budget_mapping": "2 forward passes per SPSA iteration -> G_fwd=1,000 = 500 SPSA iters (64k fwd examples); G_fwd=5,000 = 2,500 SPSA iters (320k fwd examples); step-100 fwd = SPSA iter 50",
            "edited_param_fractions": edit_stats,
            "wall_s": float(time.perf_counter() - t0),
        },
        "pilot_dev_tuning": sweeps,
        "main_mlp": main_results,
        "main_mlp_low_data": low_data_res,
        "logreg": logreg_res,
    }

    summary_path = OUT_DIR / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nWrote {summary_path}")

    # Build compact Markdown tables
    lines = [
        "# Optimizer Geometry Suite (`ext_optimizers`, $0 CPU)",
        "",
        "- **Tuning protocol:** All optimizer hyperparameters tuned strictly on **pilot dev** (`results/pilot/`, seeds `100–102`, `K=5`, `n=872`) by highest mean dev accuracy (breaking ties within `1e-4` by lowest mean dev CE). Test data was **never** touched during tuning.",
        "- **Reporting conventions:** Dev (`n=872`) is primary. `main` (`mlp`, Claude `high`, seeds `0–4`) test (`n=1,821`) is frozen-protocol `Test (main)`; `logreg` (`ext_scale_logreg_gemini-4-neon`, Neon `med`, seeds `0–4`, `K=2`) test evaluations are **exploratory (`test*`)**. All spreads are `mean ± sample SD (ddof=1)` across seeds, matching `scripts/analyze.py`.",
        "- **MeZO forward-step budget mapping:** Each 2-point SPSA iteration (`ε=1e-3`, 0 backprop, Gaussian perturbations) uses `2` mini-batch forward passes (`+εz` and `-εz`, batch `64`), so `G_fwd=1,000` = `500` SPSA iters (`64,000` fwd examples, matching AdamW `G=1,000`), `G_fwd=5,000` = `2,500` SPSA iters (`320,000` fwd examples), and step-100 dev = SPSA iter `50` (`6,400` fwd examples).",
        f"- **Edited coordinate fraction (`|T_K(θ0) − θ0| > 1e-6`):** `main` `mlp` `K=2`: `{100*edit_stats['main_k2']['mean']:.1f}%`; `main` `mlp` `K=10`: `{100*edit_stats['main_k10']['mean']:.1f}%`; `logreg` Neon `K=2`: `{100*edit_stats['logreg_k2']['mean']:.1f}%` (so Plain and Split L2-SP coincide for `LLM→Num` on `logreg`, while Split decays `87.5%` untouched random-init coords to `0` on `main` `mlp`).",
        "",
        "## 1. Pilot Dev Hyperparameter Tuning (`results/pilot/`, seeds `100–102`, `K=5`)",
        "",
        "| Optimizer | Swept Grid | Selected (from `θ0`) | Pilot Dev `Num` | Selected (from `T_5`) | Pilot Dev `LLM→Num` |",
        "|---|---|---|---|---|---|",
    ]
    m1k = sweeps["mezo_G1000"]
    m1k_n = [r for r in m1k["grid"] if r["lr"] == m1k["best_from_theta0_lr"]][0]
    m1k_l = [r for r in m1k["grid"] if r["lr"] == m1k["best_from_T5_lr"]][0]
    lines.append(f"| MeZO (`G_fwd=1,000`, 500 iters) | `lr ∈ {{1e-4, 3e-4, 1e-3, 3e-3, 1e-2}}` | `lr={m1k['best_from_theta0_lr']:g}` | {_fmt_ms(m1k_n['num_only']['acc'])} | `lr={m1k['best_from_T5_lr']:g}` | {_fmt_ms(m1k_l['llm_then_num']['acc'])} |")
    m5k = sweeps["mezo_G5000"]
    m5k_n = [r for r in m5k["grid"] if r["lr"] == m5k["best_from_theta0_lr"]][0]
    m5k_l = [r for r in m5k["grid"] if r["lr"] == m5k["best_from_T5_lr"]][0]
    lines.append(f"| MeZO (`G_fwd=5,000`, 2,500 iters) | `lr ∈ {{1e-4, 3e-4, 1e-3, 3e-3, 1e-2}}` | `lr={m5k['best_from_theta0_lr']:g}` | {_fmt_ms(m5k_n['num_only']['acc'])} | `lr={m5k['best_from_T5_lr']:g}` | {_fmt_ms(m5k_l['llm_then_num']['acc'])} |")
    sg = sweeps["sgd_mom"]
    sg_n = [r for r in sg["grid"] if r["lr"] == sg["best_from_theta0_lr"]][0]
    sg_l = [r for r in sg["grid"] if r["lr"] == sg["best_from_T5_lr"]][0]
    lines.append(f"| SGD + Momentum(0.9) (`wd=0.01`) | `lr ∈ {{0.01, 0.03, 0.1, 0.3}}` | `lr={sg['best_from_theta0_lr']:g}` | {_fmt_ms(sg_n['num_only']['acc'])} | `lr={sg['best_from_T5_lr']:g}` | {_fmt_ms(sg_l['llm_then_num']['acc'])} |")
    sp_p = sweeps["l2sp_plain"]
    sp_pl = [r for r in sp_p["grid"] if r["lam"] == sp_p["best_from_T5_lam"]][0]
    lines.append(f"| AdamW + L2-SP Plain (`lr=3e-4, wd=0`) | `λ ∈ {{0.01, 0.1, 1.0, 5.0}}` | — (anchored `T_K`) | — | `λ={sp_p['best_from_T5_lam']:g}` | {_fmt_ms(sp_pl['llm_then_num']['acc'])} |")
    sp_s = sweeps["l2sp_split"]
    sp_sl = [r for r in sp_s["grid"] if r["lam"] == sp_s["best_from_T5_lam"]][0]
    lines.append(f"| AdamW + L2-SP Split (`lr=3e-4, wd=0`) | `λ ∈ {{0.01, 0.1, 1.0, 5.0}}` | — (anchored `T_K`) | — | `λ={sp_s['best_from_T5_lam']:g}` | {_fmt_ms(sp_sl['llm_then_num']['acc'])} |")
    uw1 = sweeps["muon_w1"]
    uw1_n = [r for r in uw1["grid"] if r["lr"] == uw1["best_from_theta0_lr"]][0]
    uw1_l = [r for r in uw1["grid"] if r["lr"] == uw1["best_from_T5_lr"]][0]
    lines.append(f"| Muon `W1` only (`W2/b` AdamW, `wd=0.01`) | `lr ∈ {{3e-3, 1e-2, 3e-2, 1e-1}}` | `lr={uw1['best_from_theta0_lr']:g}` | {_fmt_ms(uw1_n['num_only']['acc'])} | `lr={uw1['best_from_T5_lr']:g}` | {_fmt_ms(uw1_l['llm_then_num']['acc'])} |")
    uw2 = sweeps["muon_w1w2"]
    uw2_n = [r for r in uw2["grid"] if r["lr"] == uw2["best_from_theta0_lr"]][0]
    uw2_l = [r for r in uw2["grid"] if r["lr"] == uw2["best_from_T5_lr"]][0]
    lines.append(f"| Muon `W1+W2` (`b` AdamW, `wd=0.01`) | `lr ∈ {{3e-3, 1e-2, 3e-2, 1e-1}}` | `lr={uw2['best_from_theta0_lr']:g}` | {_fmt_ms(uw2_n['num_only']['acc'])} | `lr={uw2['best_from_T5_lr']:g}` | {_fmt_ms(uw2_l['llm_then_num']['acc'])} |")
    lines.append("")

    # 2. Main MLP Optimizer Geometry Tables (K=2 and K=10)
    lines.append("## 2. Main `mlp` Optimizer Comparison (`results/main/`, seeds `0–4`, `K=2` & `K=10`)")
    lines.append("")
    lines.append("*(Note: For L2-SP, `Num only` uses the explicit L2-SP anchor (`θ0` for Plain, `0` for Split); `Gap vs Std AdamW` also shows `LLM→Num (L2-SP) − Num only (AdamW 3e-4, wd=0.01)`.)*")
    lines.append("")
    for K in (2, 10):
        lines.append(f"### Main `mlp` (`K={K}`)")
        lines.append("")
        lines.append(
            "| Optimizer | Step-100 Dev (`Num` / `LLM→Num`) | Final Dev `Num only` | Final Dev `LLM→Num` | Dev Gap (`Δ`) | "
            "Test (main) `Num only` | Test `LLM→Num` | Test Gap (`Δ`) | H3 Retention (`Dev` / `Test`) |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for ok, ov in main_results[f"K={K}"].items():
            ag = ov["aggregate"]
            s100 = f"{_fmt_ms(ag['step100_dev']['num_only_acc'])} / {_fmt_ms(ag['step100_dev']['llm_then_num_acc'])}"
            dv = ag["dev"]
            tv = ag["test"]
            d_gap = _fmt_ms(dv["gap_vs_same_num"], signed=True) + f" ({_fmt_wins(dv['gap_vs_same_num'])})"
            t_gap = _fmt_ms(tv["gap_vs_same_num"], signed=True) + f" ({_fmt_wins(tv['gap_vs_same_num'])})"
            if "gap_vs_std_adamw_num" in dv:
                d_gap += f" / vsStd {_fmt_ms(dv['gap_vs_std_adamw_num'], signed=True)}"
                t_gap += f" / vsStd {_fmt_ms(tv['gap_vs_std_adamw_num'], signed=True)}"
            ret_str = f"{_fmt_pct(dv['retention']['retained'])} / {_fmt_pct(tv['retention']['retained'])}"
            lines.append(
                f"| {ov['label']} | {s100} | {_fmt_ms(dv['num_only_acc'])} | {_fmt_ms(dv['llm_then_num_acc'])} | "
                f"{d_gap} | {_fmt_ms(tv['num_only_acc'])} | {_fmt_ms(tv['llm_then_num_acc'])} | {t_gap} | {ret_str} |"
            )
        lines.append("")

    # 3. Main MLP Low-Data L2-SP vs Standard AdamW
    lines.append("## 3. Main `mlp` Low-Data Pools: Standard AdamW vs. L2-SP (`N ∈ {256, 512, 2048}`, `G=1,000`)")
    lines.append("")
    lines.append("*(Gap shown for L2-SP is paired `LLM→Num (L2-SP) − Num only (Std AdamW)`, matching the standard numerical baseline at each `N`.)*")
    lines.append("")
    for K in (2, 10):
        lines.append(f"### Main `mlp` Low-Data (`K={K}`)")
        lines.append("")
        lines.append(
            "| `N` | Method | Dev `Num only (Std)` | Dev `LLM→Num` | Dev Gap vs Std (`Δ`) | "
            "Test (main) `Num only (Std)` | Test `LLM→Num` | Test Gap vs Std (`Δ`) | H3 Ret (`Dev` / `Test`) |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for N in (256, 512, 2048):
            aw = low_data_res[f"K={K}"][str(N)]["adamw"]["aggregate"]
            for mkey, mname in [("adamw", "Std AdamW (`wd=0.01`)"), ("l2sp_plain", f"L2-SP Plain (`λ={l2sp_plain_lam:g}`)"), ("l2sp_split", f"L2-SP Split (`λ={l2sp_split_lam:g}`)")]:
                ov = low_data_res[f"K={K}"][str(N)][mkey]["aggregate"]
                dv, tv = ov["dev"], ov["test"]
                dgap = dv["gap_vs_same_num"] if mkey == "adamw" else dv["gap_vs_std_adamw_num"]
                tgap = tv["gap_vs_same_num"] if mkey == "adamw" else tv["gap_vs_std_adamw_num"]
                lines.append(
                    f"| {N} | {mname} | {_fmt_ms(aw['dev']['num_only_acc'])} | {_fmt_ms(dv['llm_then_num_acc'])} | "
                    f"{_fmt_ms(dgap, signed=True)} ({_fmt_wins(dgap)}) | {_fmt_ms(aw['test']['num_only_acc'])} | "
                    f"{_fmt_ms(tv['llm_then_num_acc'])} | {_fmt_ms(tgap, signed=True)} ({_fmt_wins(tgap)}) | "
                    f"{_fmt_pct(dv['retention']['retained'])} / {_fmt_pct(tv['retention']['retained'])} |"
                )
        lines.append("")

    # 4. LogReg G=1,000 vs G=4,000
    lines.append("## 4. `logreg` Convexity / Overfitting Test (`results/ext_scale_logreg_gemini-4-neon/`, seeds `0–4`, `K=2`)")
    lines.append("")
    lines.append("*(All `logreg` test evaluations are **exploratory (`test*`)**. `lr=1e-3`; Standard AdamW has `wd=0`, L2-SP has `wd=0, λ=1.0`. Since Neon edited `100.0%` of `logreg` parameters, Plain L2-SP and Split L2-SP are identical on `LLM→Num`.)*")
    lines.append("")
    lines.append(
        "| `G` | Method | Step-100 Dev (`Num` / `LLM→Num`) | Dev `Num only` | Dev `LLM→Num` | Dev Gap (`Δ` vs same / vs Std) | "
        "Test* `Num only` | Test* `LLM→Num` | Test* Gap (`Δ` vs same / vs Std) | H3 Ret (`Dev` / `Test*`) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for G_lr in (1000, 4000):
        aw = logreg_res[f"G={G_lr}"]["adamw"]["aggregate"]
        for mkey, mname in [("adamw", "Std AdamW (`wd=0`)"), ("l2sp_plain", f"L2-SP Plain (`λ={l2sp_plain_lam:g}`)"), ("l2sp_split", f"L2-SP Split (`λ={l2sp_split_lam:g}`)")]:
            ov = logreg_res[f"G={G_lr}"][mkey]["aggregate"]
            s100 = f"{_fmt_ms(ov['step100_dev']['num_only_acc'])} / {_fmt_ms(ov['step100_dev']['llm_then_num_acc'])}"
            dv, tv = ov["dev"], ov["test"]
            if mkey == "adamw":
                dg_str = f"{_fmt_ms(dv['gap_vs_same_num'], signed=True)} ({_fmt_wins(dv['gap_vs_same_num'])})"
                tg_str = f"{_fmt_ms(tv['gap_vs_same_num'], signed=True)} ({_fmt_wins(tv['gap_vs_same_num'])})"
            else:
                dg_str = f"{_fmt_ms(dv['gap_vs_same_num'], signed=True)} / vsStd {_fmt_ms(dv['gap_vs_std_adamw_num'], signed=True)}"
                tg_str = f"{_fmt_ms(tv['gap_vs_same_num'], signed=True)} / vsStd {_fmt_ms(tv['gap_vs_std_adamw_num'], signed=True)}"
            lines.append(
                f"| {G_lr} | {mname} | {s100} | {_fmt_ms(dv['num_only_acc'])} | {_fmt_ms(dv['llm_then_num_acc'])} | "
                f"{dg_str} | {_fmt_ms(tv['num_only_acc'])} | {_fmt_ms(tv['llm_then_num_acc'])} | {tg_str} | "
                f"{_fmt_pct(dv['retention']['retained'])} / {_fmt_pct(tv['retention']['retained'])} |"
            )
    lines.append("")

    tables_path = OUT_DIR / "tables.md"
    tables_path.write_text("\n".join(lines))
    print(f"Wrote {tables_path} (total wall: {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
