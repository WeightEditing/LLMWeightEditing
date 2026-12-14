"""Final CPU micro-checks ($0):
  1. Unifying Test: attn640 + L2-SP Plain (lambda in {0.1, 1.0, 5.0}) vs Standard AdamW (lambda=0)
     from saved T_2(theta0) (matched K=2) and T_3(theta0) (round03 separate), seeds 0-4:
       (a) Dev (872), Dev Neg (200), Test* (1,821), Test* Neg (371), plus Seed-3 dev curve
           across steps [0, 100, 200, 400, 600, 1000].
       (b) 48 minimal pairs: Overall Flip, DirFlip, AlignedDelta, (a) Adj-Pos Flip/DeltaLogit,
           and mean unnegated base margin |z_pos - z_neg|.
  2. Three Missing Diagnostics from Saved Checkpoints / JSONs:
       (a) Test* Negation (n=371) under confound-free attention ablations (Normal, Uniform 1/L,
           pos_emb=0, Off) across NG(theta0), T2, T3, NG(T2), NG(T3), T2(NG).
       (b) Minimal-pair base margin inflation: mean |z_unneg| vs AlignedDelta across checkpoints.
       (c) Low-data early-stop step g* (best dev CE) from results/ext_low_data/summary.json.
  3. SGD+Momentum(0.9) vs AdamW Mechanistic Unit-Survival Check on main MLP (K=2 and K=10, s0-4):
       Per-unit W1 row cosine similarity & norm ratio split by top-2 largest-norm LLM units
       vs remaining 14 untouched units, plus W2 cosine survival and Seed-3 K=2 edge case.

Outputs:
  - results/final_micro_checks.json
  - results/final_micro_checks.md

Usage:
  .venv/bin/python scripts/ext_final_micro_checks.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze import retention  # noqa: E402
from scripts.ext_attn_circuit_probe import (  # noqa: E402
    ABLATION_MODES,
    CKPT_LABELS,
    CKPT_ORDER,
    NEG,
    build_minimal_pairs,
    eval_logits_acc_ce,
    eval_minimal_pairs,
    forward_mode,
)
from scripts.ext_optimizers import train_torch_opt  # noqa: E402
from src import attn_model, data  # noqa: E402
from src.model import evaluate, get_params, init_params, to_module, train_adamw  # noqa: E402

PROTOCOL = json.load(open(ROOT / "protocol.json"))
ATTN_DIR = ROOT / "results" / "ext_scale_attn640_gemini-4-neon"
MAIN_DIR = ROOT / "results" / "main"
LOW_DATA_PATH = ROOT / "results" / "ext_low_data" / "summary.json"
OPT_PATH = ROOT / "results" / "ext_optimizers" / "summary.json"
OUT_JSON = ROOT / "results" / "final_micro_checks.json"
OUT_MD = ROOT / "results" / "final_micro_checks.md"

ATTN_SEEDS = [0, 1, 2, 3, 4, 5, 6, 7]
MAIN_SEEDS = [0, 1, 2, 3, 4]
LAMBDAS = [0.0, 0.1, 1.0, 5.0]
CURVE_STEPS = (0, 100, 200, 400, 600, 1000)

ATTN640_KEY_MAP = {
    "E": "E",
    "P": "pos_emb",
    "Wq.weight": "W_Q",
    "Wk.weight": "W_K",
    "Wv.weight": "W_V",
    "b1": "b1",
    "out.weight": "W2",
    "out.bias": "b2",
}


def _ms(vals: list[float]) -> dict:
    """Mean and sample SD (ddof=1), matching scripts/analyze.py."""
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "values": [float(x) for x in arr],
    }


def _fmt_ms(d: dict, prec: int = 4, signed: bool = False) -> str:
    fmt = f"{{:{'+' if signed else ''}.{prec}f}} ± {{:.{prec}f}}"
    return fmt.format(d["mean"], d["sd"])


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.dot(a.ravel(), b.ravel()) / (na * nb))


def train_attn640_l2sp_plain(
    p0: dict,
    X: np.ndarray,
    M: np.ndarray,
    y: np.ndarray,
    G: int,
    lr: float,
    lam: float,
    seed: int,
    batch_size: int = 64,
    eval_fn=None,
    eval_steps: tuple[int, ...] = (),
) -> tuple[dict, dict]:
    """Deterministic AdamW (wd=0) + decoupled L2-SP Plain shrinkage anchored at p0."""
    m = to_module(p0, arch="attn640")
    named = dict(m.named_parameters())
    assert set(named.keys()) == set(ATTN640_KEY_MAP.keys())
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    anc_t = {
        pname: torch.from_numpy(np.asarray(p0[pkey], dtype=np.float32))
        for pname, pkey in ATTN640_KEY_MAP.items()
    }

    Xt = torch.from_numpy(X)
    Mt = torch.from_numpy(M)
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

        loss = F.cross_entropy(m(Xt[idx], Mt[idx]), yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

        if lam > 0.0:
            with torch.no_grad():
                for pname, p in named.items():
                    p.add_(p - anc_t[pname], alpha=-lr * lam)

        if eval_fn is not None and step in eval_set:
            curve[step] = eval_fn(get_params(m))

    return get_params(m), {"steps": G, "wall_s": time.perf_counter() - t0, "curve": curve}


def eval_min_pairs_with_margin(
    p: dict,
    pairs: list[dict],
    Xu: np.ndarray,
    Mu: np.ndarray,
    Xn: np.ndarray,
    Mn: np.ndarray,
    mode: str = "normal",
) -> dict:
    """Extend eval_minimal_pairs with unnegated base margin |z_pos - z_neg|."""
    res = eval_minimal_pairs(p, pairs, Xu, Mu, Xn, Mn, mode=mode)
    zu, _ = forward_mode(p, Xu, Mu, mode=mode)
    zn, _ = forward_mode(p, Xn, Mn, mode=mode)
    dzu = zu[:, 1] - zu[:, 0]
    dzn = zn[:, 1] - zn[:, 0]
    cats = np.array([r["cat"] for r in pairs])
    abs_u = np.abs(dzu)
    abs_n = np.abs(dzn)
    res["overall"]["mean_abs_unneg_margin"] = float(abs_u.mean())
    res["overall"]["mean_abs_neg_margin"] = float(abs_n.mean())
    for c in ("a_adj_pos", "b_adj_neg", "c_intervening", "d_distant"):
        m = cats == c
        res[c]["mean_abs_unneg_margin"] = float(abs_u[m].mean())
        res[c]["mean_abs_neg_margin"] = float(abs_n[m].mean())
    return res


def run_block1_and_block2_attn(d: dict, test_texts: list[str]) -> tuple[dict, dict]:
    """Run Block 1 (attn640 + L2-SP Plain) and Block 2a/2b (test_neg ablations & base margin)."""
    cfg = json.load(open(ATTN_DIR / "config.json"))
    cp_ref = json.load(open(ATTN_DIR / "circuit_probe.json"))
    G, lr, wd, batch_size = int(cfg["G"]), float(cfg["lr"]), float(cfg["wd"]), int(cfg["batch_size"])
    assert abs(wd) < 1e-12 and G == 1000 and abs(lr - 3e-4) < 1e-12

    vocab = attn_model.build_vocab(d["features"], d["pool_text"], n_words=640)
    Xp, Mp = attn_model.encode(d["pool_text"], vocab)
    Xd, Md = attn_model.encode(d["dev_text"], vocab)
    Xt, Mt = attn_model.encode(test_texts, vocab)
    yp, yd, yt = d["y_pool"], d["y_dev"], d["y_test"]

    neg_dev = np.array([any(t in NEG for t in data.analyzer(s)) for s in d["dev_text"]])
    neg_test = np.array([any(t in NEG for t in data.analyzer(s)) for s in test_texts])
    assert int(neg_dev.sum()) == 200, f"Expected 200 dev neg, got {neg_dev.sum()}"
    assert int(neg_test.sum()) == 371, f"Expected 371 test neg, got {neg_test.sum()}"

    slices = {
        "dev": (Xd, Md, yd),
        "dev_neg": (Xd[neg_dev], Md[neg_dev], yd[neg_dev]),
        "dev_non_neg": (Xd[~neg_dev], Md[~neg_dev], yd[~neg_dev]),
        "test": (Xt, Mt, yt),
        "test_neg": (Xt[neg_test], Mt[neg_test], yt[neg_test]),
        "test_non_neg": (Xt[~neg_test], Mt[~neg_test], yt[~neg_test]),
    }

    pairs = build_minimal_pairs(vocab)
    Xu, Mu = attn_model.encode([p["unneg"] for p in pairs], vocab)
    Xn, Mn = attn_model.encode([p["neg"] for p in pairs], vocab)

    # ---- Block 2a & 2b: saved checkpoints + N_G(T2), N_G(T3) ----
    b2_per_seed = {}
    b1_per_seed: dict[str, dict[str, dict]] = {"K=2": {}, "K=3": {}}
    ref_ckpts_per_seed: dict[int, dict[str, dict]] = {}

    for s in ATTN_SEEDS:
        sd = ATTN_DIR / f"seed{s}"
        th0 = dict(np.load(sd / "theta0.npz"))
        ng = dict(np.load(sd / "num_only.npz"))
        t2 = dict(np.load(sd / "llm_from_init" / "round02_params.npz"))
        t3 = dict(np.load(sd / "llm_from_init" / "round03_params.npz"))
        t2_ng = dict(np.load(sd / "llm_after_num" / "round02_params.npz"))

        ng_rep, _ = train_adamw(th0, Xp, yp, G, lr, wd, s, batch_size=batch_size, M=Mp, arch="attn640")
        replay_diff = max(float(np.abs(ng_rep[k] - ng[k]).max()) for k in ng)
        assert replay_diff < 1e-5, f"attn640 seed {s} N_G(theta0) replay diff {replay_diff:.3e}"

        ng_t2, _ = train_adamw(t2, Xp, yp, G, lr, wd, s, batch_size=batch_size, M=Mp, arch="attn640")
        ng_t3, _ = train_adamw(t3, Xp, yp, G, lr, wd, s, batch_size=batch_size, M=Mp, arch="attn640")

        ckpts = {
            "NG_theta0": ng,
            "T2_theta0": t2,
            "T3_theta0": t3,
            "NG_T2_theta0": ng_t2,
            "NG_T3_theta0": ng_t3,
            "T2_NG_theta0": t2_ng,
        }
        ref_ckpts_per_seed[s] = ckpts

        # Verify against circuit_probe.json on dev, dev_neg, test, and minimal_pairs
        seed_cp = cp_ref["per_seed"][str(s)]
        abl_test_neg = {}
        abl_full_check = {}
        mp_margins = {}
        for cname in CKPT_ORDER:
            p = ckpts[cname]
            abl_test_neg[cname] = {}
            abl_full_check[cname] = {}
            for mode in ABLATION_MODES:
                z_tn, _ = forward_mode(p, *slices["test_neg"][:2], mode=mode)
                ev_tn = eval_logits_acc_ce(z_tn, slices["test_neg"][2])
                abl_test_neg[cname][mode] = ev_tn

                # Cross-check dev_neg against circuit_probe.json
                z_dn, _ = forward_mode(p, *slices["dev_neg"][:2], mode=mode)
                ev_dn = eval_logits_acc_ce(z_dn, slices["dev_neg"][2])
                ref_dn = seed_cp["ablations"][cname][mode]["dev_neg"]
                assert abs(ev_dn["acc"] - ref_dn["acc"]) < 1e-7
                assert abs(ev_dn["ce"] - ref_dn["ce"]) < 1e-7
                abl_full_check[cname][mode] = ev_dn

            mp_norm = eval_min_pairs_with_margin(p, pairs, Xu, Mu, Xn, Mn, mode="normal")
            ref_mp = seed_cp["minimal_pairs"][cname]["normal"]["overall"]
            assert abs(mp_norm["overall"]["flip_rate"] - ref_mp["flip_rate"]) < 1e-7
            assert abs(mp_norm["overall"]["aligned_logit_shift"] - ref_mp["aligned_logit_shift"]) < 1e-7
            mp_margins[cname] = mp_norm

        b2_per_seed[str(s)] = {
            "replay_diff": replay_diff,
            "test_neg_ablations": abl_test_neg,
            "minimal_pairs": mp_margins,
        }

    # Aggregate Block 2a & 2b
    agg_test_neg = {}
    skeys = [str(s) for s in ATTN_SEEDS]
    for cname in CKPT_ORDER:
        agg_test_neg[cname] = {
            mode: {
                metric: _ms([b2_per_seed[s]["test_neg_ablations"][cname][mode][metric] for s in skeys])
                for metric in ("acc", "ce")
            }
            for mode in ABLATION_MODES
        }
        agg_test_neg[cname]["drops_from_normal"] = {
            mode: _ms([
                b2_per_seed[s]["test_neg_ablations"][cname]["normal"]["acc"]
                - b2_per_seed[s]["test_neg_ablations"][cname][mode]["acc"]
                for s in skeys
            ])
            for mode in ("uniform", "pos_zero", "off")
        }

    agg_margin = {}
    for cname in CKPT_ORDER:
        agg_margin[cname] = {
            m: _ms([b2_per_seed[s]["minimal_pairs"][cname]["overall"][m] for s in skeys])
            for m in (
                "mean_abs_unneg_margin",
                "mean_abs_neg_margin",
                "aligned_logit_shift",
                "flip_rate",
                "dir_flip_rate",
                "base_pol_acc",
            )
        }

    # ---- Block 1: attn640 + L2-SP Plain (lambda in {0, 0.1, 1.0, 5.0}) from T_2 and T_3 ----
    b1_agg: dict[str, dict] = {}
    for K, ck_key in ((2, "T2_theta0"), (3, "T3_theta0")):
        k_tag = f"K={K}"
        b1_per_seed[k_tag] = {}
        for lam in LAMBDAS:
            lam_key = f"lam={lam:g}"
            b1_per_seed[k_tag][lam_key] = {}
            for s in ATTN_SEEDS:
                ck_s = ref_ckpts_per_seed[s]
                tk = ck_s[ck_key]
                ng = ck_s["NG_theta0"]
                t2_ng = ck_s["T2_NG_theta0"]

                def _eval_curve(p_cur: dict) -> dict:
                    z_d, _ = forward_mode(p_cur, Xd, Md, mode="normal")
                    return eval_logits_acc_ce(z_d, yd)

                p_final, log = train_attn640_l2sp_plain(
                    tk, Xp, Mp, yp, G=G, lr=lr, lam=lam, seed=s, batch_size=batch_size,
                    eval_fn=_eval_curve, eval_steps=CURVE_STEPS,
                )

                # Verify lambda=0 reproduces N_G(T_K(theta0))
                if lam == 0.0:
                    ref_ng_tk = ck_s[f"NG_{ck_key}"]
                    lam0_diff = max(float(np.abs(p_final[k] - ref_ng_tk[k]).max()) for k in ref_ng_tk)
                    assert lam0_diff < 1e-6, f"K={K} seed={s} lam=0 diff {lam0_diff:.3e}"

                slice_metrics = {}
                preds = {}
                preds_tk = {}
                preds_ng = {}
                preds_t2ng = {}
                for sp, (Xsp, Msp, ysp) in slices.items():
                    z_f, _ = forward_mode(p_final, Xsp, Msp, mode="normal")
                    slice_metrics[sp] = eval_logits_acc_ce(z_f, ysp)
                    preds[sp] = z_f.argmax(1)

                    z_tk, _ = forward_mode(tk, Xsp, Msp, mode="normal")
                    preds_tk[sp] = z_tk.argmax(1)

                    z_ng, _ = forward_mode(ng, Xsp, Msp, mode="normal")
                    preds_ng[sp] = z_ng.argmax(1)

                    z_t2ng, _ = forward_mode(t2_ng, Xsp, Msp, mode="normal")
                    preds_t2ng[sp] = z_t2ng.argmax(1)

                ret_sp = {
                    sp: retention(preds_tk[sp], preds[sp], preds_ng[sp], slices[sp][2])
                    for sp in ("dev", "dev_neg", "test", "test_neg")
                }

                # Strictly matched K=2 Delta_s = A(T_2(N_G(theta0))) - A(Opt(T_2(theta0)))
                delta_s_k2 = None
                if K == 2:
                    delta_s_k2 = {
                        sp: float(
                            eval_logits_acc_ce(forward_mode(t2_ng, *slices[sp][:2], "normal")[0], slices[sp][2])["acc"]
                            - slice_metrics[sp]["acc"]
                        )
                        for sp in ("dev", "dev_neg", "test", "test_neg")
                    }

                gap_vs_ng = {
                    sp: float(
                        slice_metrics[sp]["acc"]
                        - eval_logits_acc_ce(forward_mode(ng, *slices[sp][:2], "normal")[0], slices[sp][2])["acc"]
                    )
                    for sp in ("dev", "dev_neg", "test", "test_neg")
                }

                mp_res = eval_min_pairs_with_margin(p_final, pairs, Xu, Mu, Xn, Mn, mode="normal")
                rel_d = float(
                    np.linalg.norm(
                        np.concatenate([p_final[k].ravel() - tk[k].ravel() for k in sorted(tk)])
                    )
                    / (np.linalg.norm(np.concatenate([tk[k].ravel() for k in sorted(tk)])) + 1e-12)
                )

                b1_per_seed[k_tag][lam_key][str(s)] = {
                    "slices": slice_metrics,
                    "gap_vs_NG_theta0": gap_vs_ng,
                    "delta_s_k2": delta_s_k2,
                    "retention_vs_TK": ret_sp,
                    "minimal_pairs": mp_res,
                    "rel_param_change_from_TK": rel_d,
                    "dev_curve": {str(st): log["curve"][st] for st in CURVE_STEPS},
                }

        # Aggregate across seeds for K
        k_agg = {}
        for lam in LAMBDAS:
            lam_key = f"lam={lam:g}"
            ps = b1_per_seed[k_tag][lam_key]
            sl_agg = {
                sp: {
                    m: _ms([ps[s]["slices"][sp][m] for s in skeys])
                    for m in ("acc", "ce")
                }
                for sp in ("dev", "dev_neg", "dev_non_neg", "test", "test_neg", "test_non_neg")
            }
            gap_agg = {
                sp: _ms([ps[s]["gap_vs_NG_theta0"][sp] for s in skeys])
                for sp in ("dev", "dev_neg", "test", "test_neg")
            }
            ds_agg = None
            if K == 2:
                ds_agg = {
                    sp: _ms([ps[s]["delta_s_k2"][sp] for s in skeys])
                    for sp in ("dev", "dev_neg", "test", "test_neg")
                }
            ret_agg = {
                sp: {
                    m: _ms([ps[s]["retention_vs_TK"][sp][m] for s in skeys])
                    for m in ("retained", "reference", "pred_agreement_with_src")
                }
                for sp in ("dev", "dev_neg", "test", "test_neg")
            }
            mp_agg = {
                "overall": {
                    m: _ms([ps[s]["minimal_pairs"]["overall"][m] for s in skeys])
                    for m in (
                        "flip_rate",
                        "dir_flip_rate",
                        "base_pol_acc",
                        "aligned_logit_shift",
                        "mean_abs_unneg_margin",
                        "mean_abs_neg_margin",
                    )
                },
                "a_adj_pos": {
                    m: _ms([ps[s]["minimal_pairs"]["a_adj_pos"][m] for s in skeys])
                    for m in ("flip_rate", "dir_flip_rate", "logit_diff_shift", "aligned_logit_shift")
                },
            }
            k_agg[lam_key] = {
                "lam": lam,
                "slices": sl_agg,
                "gap_vs_NG_theta0": gap_agg,
                "delta_s_k2": ds_agg,
                "retention_vs_TK": ret_agg,
                "minimal_pairs": mp_agg,
                "rel_param_change_from_TK": _ms([ps[s]["rel_param_change_from_TK"] for s in skeys]),
                "seed3_dev_curve": ps["3"]["dev_curve"],
                "mean_dev_curve": {
                    str(st): {
                        "acc": _ms([ps[s]["dev_curve"][str(st)]["acc"] for s in skeys]),
                        "ce": _ms([ps[s]["dev_curve"][str(st)]["ce"] for s in skeys]),
                    }
                    for st in CURVE_STEPS
                },
            }
        # Also store T_K(theta0), N_G(theta0), T_2(N_G(theta0)) baselines on the exact same slices
        base_agg = {}
        for cname in ("NG_theta0", ck_key, "T2_NG_theta0"):
            base_agg[cname] = {
                sp: {
                    m: _ms([
                        eval_logits_acc_ce(forward_mode(ref_ckpts_per_seed[s][cname], *slices[sp][:2], "normal")[0], slices[sp][2])[m]
                        for s in ATTN_SEEDS
                    ])
                    for m in ("acc", "ce")
                }
                for sp in ("dev", "dev_neg", "test", "test_neg")
            }
            base_agg[cname]["minimal_pairs"] = {
                "overall": {
                    m: _ms([
                        eval_min_pairs_with_margin(ref_ckpts_per_seed[s][cname], pairs, Xu, Mu, Xn, Mn, "normal")["overall"][m]
                        for s in ATTN_SEEDS
                    ])
                    for m in ("flip_rate", "dir_flip_rate", "aligned_logit_shift", "mean_abs_unneg_margin")
                },
                "a_adj_pos": {
                    m: _ms([
                        eval_min_pairs_with_margin(ref_ckpts_per_seed[s][cname], pairs, Xu, Mu, Xn, Mn, "normal")["a_adj_pos"][m]
                        for s in ATTN_SEEDS
                    ])
                    for m in ("flip_rate", "logit_diff_shift")
                },
            }

        b1_agg[k_tag] = {"baselines": base_agg, "l2sp_grid": k_agg}

    block1 = {
        "dir": str(ATTN_DIR.relative_to(ROOT)),
        "seeds": ATTN_SEEDS,
        "hyperparams": {"G": G, "lr": lr, "wd": 0.0, "batch_size": batch_size, "lambdas": LAMBDAS},
        "slice_sizes": {sp: int(len(slices[sp][2])) for sp in slices},
        "aggregate": b1_agg,
        "per_seed": b1_per_seed,
    }
    block2_attn = {
        "slice_sizes": {sp: int(len(slices[sp][2])) for sp in slices},
        "test_neg_ablations": {"aggregate": agg_test_neg, "per_seed": {s: b2_per_seed[s]["test_neg_ablations"] for s in skeys}},
        "minimal_pair_base_margins": {"aggregate": agg_margin, "per_seed": {s: b2_per_seed[s]["minimal_pairs"] for s in skeys}},
    }
    return block1, block2_attn


def run_block2c_low_data_gstar() -> dict:
    """Extract mean +- SD (and min/max) best-dev-CE stopping step g* from ext_low_data/summary.json."""
    ld = json.load(open(LOW_DATA_PATH))
    pool_sizes = [str(n) for n in ld["metadata"]["pool_sizes"]]
    out: dict[str, dict] = {}
    for ckey, cfg in ld["configs"].items():
        seeds = [str(s) for s in cfg["seeds"]]
        by_n = {}
        for n_str in pool_sizes:
            p_n = cfg["per_N"][n_str]
            agg_ce = p_n["aggregate"]["best_dev_ce"]
            num_steps = [int(p_n["per_seed"][s]["num_only"]["best_dev_ce"]["step"]) for s in seeds]
            l2n_steps = [int(p_n["per_seed"][s]["llm_then_num"]["best_dev_ce"]["step"]) for s in seeds]
            # Verify against stored aggregate
            assert abs(agg_ce["num_only_step"]["mean"] - np.mean(num_steps)) < 1e-9
            assert abs(agg_ce["llm_then_num_step"]["mean"] - np.mean(l2n_steps)) < 1e-9
            by_n[n_str] = {
                "num_only_gstar": {
                    **agg_ce["num_only_step"],
                    "min": int(min(num_steps)),
                    "max": int(max(num_steps)),
                    "n_gt_zero": int(sum(st > 0 for st in num_steps)),
                },
                "llm_then_num_gstar": {
                    **agg_ce["llm_then_num_step"],
                    "min": int(min(l2n_steps)),
                    "max": int(max(l2n_steps)),
                    "n_gt_zero": int(sum(st > 0 for st in l2n_steps)),
                },
                "dev_ce_delta_at_gstar": _ms([
                    p_n["per_seed"][s]["llm_then_num"]["best_dev_ce"]["dev"]["ce"]
                    - p_n["per_seed"][s]["llm_then_num"]["curve"][0]["dev"]["ce"]
                    for s in seeds
                ]),
                "dev_acc_delta_at_gstar": _ms([
                    p_n["per_seed"][s]["llm_then_num"]["best_dev_ce"]["dev"]["acc"]
                    - p_n["per_seed"][s]["llm_then_num"]["curve"][0]["dev"]["acc"]
                    for s in seeds
                ]),
            }
        out[ckey] = {
            "label": cfg["label"],
            "arch": cfg["arch"],
            "K": cfg["K"],
            "seeds": cfg["seeds"],
            "test_is_exploratory": cfg["test_is_exploratory"],
            "by_N": by_n,
        }
    return out


def _unit_survival_metrics(p_init: dict, p_final: dict, th0: dict) -> dict:
    """Compute per-unit W1 row cosine/norm ratios (top-2 largest-norm vs remaining 14) and W2 survival."""
    W1_i = np.asarray(p_init["W1"], dtype=np.float64)
    W1_f = np.asarray(p_final["W1"], dtype=np.float64)
    W2_i = np.asarray(p_init["W2"], dtype=np.float64)
    W2_f = np.asarray(p_final["W2"], dtype=np.float64)
    W1_0 = np.asarray(th0["W1"], dtype=np.float64)

    n_units = W1_i.shape[0]
    w1_norms_i = np.linalg.norm(W1_i, axis=1)
    w1_norms_f = np.linalg.norm(W1_f, axis=1)
    w1_dnorms = np.linalg.norm(W1_i - W1_0, axis=1)
    edited_units = [int(j) for j in np.flatnonzero(w1_dnorms > 1e-6)]

    order = np.argsort(w1_norms_i)[::-1]
    top2_idx = [int(j) for j in order[:2]]
    rest14_idx = [int(j) for j in order[2:]]

    w1_row_cos = [float(_cosine(W1_f[j], W1_i[j])) for j in range(n_units)]
    w1_row_norm_ratio = [float(w1_norms_f[j] / (w1_norms_i[j] + 1e-12)) for j in range(n_units)]

    w2_col_norms_i = np.linalg.norm(W2_i, axis=0)
    w2_col_norms_f = np.linalg.norm(W2_f, axis=0)
    w2_col_cos = [float(_cosine(W2_f[:, j], W2_i[:, j])) for j in range(n_units)]
    w2_col_norm_ratio = [float(w2_col_norms_f[j] / (w2_col_norms_i[j] + 1e-12)) for j in range(n_units)]

    ld_i = W2_i[1] - W2_i[0]
    ld_f = W2_f[1] - W2_f[0]

    return {
        "n_edited_w1_units": len(edited_units),
        "edited_w1_units": edited_units,
        "is_theta0_unchanged": bool(max(float(np.abs(p_init[k] - th0[k]).max()) for k in th0) < 1e-6),
        "top2_idx": top2_idx,
        "rest14_idx": rest14_idx,
        "top2_init_w1_norms": [float(w1_norms_i[j]) for j in top2_idx],
        "top2_final_w1_norms": [float(w1_norms_f[j]) for j in top2_idx],
        "rest14_init_w1_norm_mean": float(np.mean([w1_norms_i[j] for j in rest14_idx])),
        "rest14_final_w1_norm_mean": float(np.mean([w1_norms_f[j] for j in rest14_idx])),
        "w1_top2_cos_mean": float(np.mean([w1_row_cos[j] for j in top2_idx])),
        "w1_top2_norm_ratio_mean": float(np.mean([w1_row_norm_ratio[j] for j in top2_idx])),
        "w1_rest14_cos_mean": float(np.mean([w1_row_cos[j] for j in rest14_idx])),
        "w1_rest14_norm_ratio_mean": float(np.mean([w1_row_norm_ratio[j] for j in rest14_idx])),
        "w1_full_cos": _cosine(W1_f, W1_i),
        "w2_full_cos": _cosine(W2_f, W2_i),
        "w2_full_norm_ratio": float(np.linalg.norm(W2_f) / (np.linalg.norm(W2_i) + 1e-12)),
        "w2_logit_diff_cos": _cosine(ld_f, ld_i),
        "w2_logit_diff_norm_ratio": float(np.linalg.norm(ld_f) / (np.linalg.norm(ld_i) + 1e-12)),
        "w2_top2_col_cos_mean": float(np.mean([w2_col_cos[j] for j in top2_idx])),
        "w2_top2_col_norm_ratio_mean": float(np.mean([w2_col_norm_ratio[j] for j in top2_idx])),
        "w2_rest14_col_cos_mean": float(np.mean([w2_col_cos[j] for j in rest14_idx])),
        "w2_rest14_col_norm_ratio_mean": float(np.mean([w2_col_norm_ratio[j] for j in rest14_idx])),
        "per_unit_w1_cos": w1_row_cos,
        "per_unit_w1_norm_ratio": w1_row_norm_ratio,
        "per_unit_w2_col_cos": w2_col_cos,
        "per_unit_w2_col_norm_ratio": w2_col_norm_ratio,
    }


def run_block3_sgd_vs_adamw(d: dict) -> dict:
    """Replay AdamW vs SGD+Mom(0.9) on main MLP (K=2 and K=10, seeds 0-4) and measure unit survival."""
    Xp, yp = d["X_pool"], d["y_pool"]
    Xd, yd = d["X_dev"], d["y_dev"]
    Xt, yt = d["X_test"], d["y_test"]

    opt_ref = json.load(open(OPT_PATH)) if OPT_PATH.exists() else None
    out: dict[str, dict] = {}

    for K in (2, 10):
        k_tag = f"K={K}"
        per_seed = {}
        for s in MAIN_SEEDS:
            sd = MAIN_DIR / f"seed{s}"
            th0 = dict(np.load(sd / "theta0.npz"))
            th0_ref = init_params(s, arch="mlp")
            assert max(float(np.abs(th0[k] - th0_ref[k]).max()) for k in th0) < 1e-6

            ng_saved = dict(np.load(sd / "num_only.npz"))
            ng_rep, _ = train_torch_opt(th0, Xp, yp, 1000, s, "adamw", lr=3e-4, wd=0.01, arch="mlp")
            assert max(float(np.abs(ng_rep[k] - ng_saved[k]).max()) for k in ng_saved) < 1e-5

            tk = dict(np.load(sd / "llm_from_init" / f"round{K:02d}_params.npz"))
            ev_tk_dev = evaluate(tk, Xd, yd, arch="mlp")
            ev_ng_dev = evaluate(ng_saved, Xd, yd, arch="mlp")

            p_adamw, _ = train_torch_opt(tk, Xp, yp, 1000, s, "adamw", lr=3e-4, wd=0.01, arch="mlp")
            p_sgd, _ = train_torch_opt(tk, Xp, yp, 1000, s, "sgd_mom", lr=0.03, wd=0.01, arch="mlp")

            ev_aw_dev = evaluate(p_adamw, Xd, yd, arch="mlp")
            ev_aw_test = evaluate(p_adamw, Xt, yt, arch="mlp")
            ev_sg_dev = evaluate(p_sgd, Xd, yd, arch="mlp")
            ev_sg_test = evaluate(p_sgd, Xt, yt, arch="mlp")

            if opt_ref is not None:
                ref_aw = opt_ref["main_mlp"][k_tag]["adamw"]["per_seed"][s]["final"]
                ref_sg = opt_ref["main_mlp"][k_tag]["sgd_mom"]["per_seed"][s]["final"]
                assert abs(ev_aw_dev["acc"] - ref_aw["dev"]["llm_then_num"]["acc"]) < 1e-7
                assert abs(ev_aw_test["acc"] - ref_aw["test"]["llm_then_num"]["acc"]) < 1e-7
                assert abs(ev_sg_dev["acc"] - ref_sg["dev"]["llm_then_num"]["acc"]) < 1e-7
                assert abs(ev_sg_test["acc"] - ref_sg["test"]["llm_then_num"]["acc"]) < 1e-7

            ret_aw_dev = retention(ev_tk_dev["pred"], ev_aw_dev["pred"], ev_ng_dev["pred"], yd)
            ret_sg_dev = retention(ev_tk_dev["pred"], ev_sg_dev["pred"], ev_ng_dev["pred"], yd)

            per_seed[str(s)] = {
                "tk_dev_acc": float(ev_tk_dev["acc"]),
                "adamw": {
                    "dev_acc": float(ev_aw_dev["acc"]),
                    "test_acc": float(ev_aw_test["acc"]),
                    "dev_retention": float(ret_aw_dev["retained"]),
                    "survival": _unit_survival_metrics(tk, p_adamw, th0),
                },
                "sgd_mom": {
                    "dev_acc": float(ev_sg_dev["acc"]),
                    "test_acc": float(ev_sg_test["acc"]),
                    "dev_retention": float(ret_sg_dev["retained"]),
                    "survival": _unit_survival_metrics(tk, p_sgd, th0),
                },
            }

        def _agg_subset(seed_list: list[int]) -> dict:
            sks = [str(s) for s in seed_list]
            res = {}
            for opt_name in ("adamw", "sgd_mom"):
                res[opt_name] = {
                    "dev_acc": _ms([per_seed[s][opt_name]["dev_acc"] for s in sks]),
                    "test_acc": _ms([per_seed[s][opt_name]["test_acc"] for s in sks]),
                    "dev_retention": _ms([per_seed[s][opt_name]["dev_retention"] for s in sks]),
                    "survival": {
                        metric: _ms([per_seed[s][opt_name]["survival"][metric] for s in sks])
                        for metric in (
                            "w1_top2_cos_mean",
                            "w1_top2_norm_ratio_mean",
                            "w1_rest14_cos_mean",
                            "w1_rest14_norm_ratio_mean",
                            "w1_full_cos",
                            "w2_full_cos",
                            "w2_full_norm_ratio",
                            "w2_logit_diff_cos",
                            "w2_logit_diff_norm_ratio",
                            "w2_top2_col_cos_mean",
                            "w2_top2_col_norm_ratio_mean",
                            "w2_rest14_col_cos_mean",
                            "w2_rest14_col_norm_ratio_mean",
                        )
                    },
                }
            return res

        edited_seeds = [s for s in MAIN_SEEDS if not per_seed[str(s)]["adamw"]["survival"]["is_theta0_unchanged"]]
        out[k_tag] = {
            "all_5_seeds": MAIN_SEEDS,
            "edited_seeds": edited_seeds,
            "aggregate_all5": _agg_subset(MAIN_SEEDS),
            "aggregate_edited": _agg_subset(edited_seeds) if edited_seeds != MAIN_SEEDS else None,
            "per_seed": per_seed,
        }

    return {
        "dir": str(MAIN_DIR.relative_to(ROOT)),
        "seeds": MAIN_SEEDS,
        "hparams": {
            "G": 1000,
            "batch_size": 64,
            "adamw": {"lr": 3e-4, "wd": 0.01},
            "sgd_mom": {"lr": 0.03, "momentum": 0.9, "wd": 0.01},
        },
        "results": out,
    }


def render_markdown(res: dict) -> str:
    b1 = res["block1_attn640_l2sp"]
    b2a = res["block2_diagnostics"]["test_neg_ablations"]["aggregate"]
    b2b = res["block2_diagnostics"]["minimal_pair_base_margins"]["aggregate"]
    b2c = res["block2_diagnostics"]["low_data_gstar"]
    b3 = res["block3_sgd_vs_adamw"]["results"]

    L = [
        "# Final CPU Micro-Checks (`$0`)",
        "",
        f"All spreads are `mean ± sample SD (ddof=1)` across seeds (`n={len(ATTN_SEEDS)}` for `attn640`, `n={len(MAIN_SEEDS)}` for `main` `mlp`). "
        "Dev (`n=872`) is primary; `main` test (`n=1,821`) is frozen-protocol, and all non-main test evaluations are marked **exploratory (`test*`)**.",
        "",
        "---",
        "",
        "## Block 1: Unifying Test — `attn640` + L2-SP Plain (`λ ∈ {0, 0.1, 1.0, 5.0}`, `lr=3e-4, wd=0, G=1,000`)",
        "",
        "Note: `λ=0` (`wd=0`) reproduces standard `N_G(T_K(θ0))` (`max_abs_diff < 1e-6`). Primary paired `Δ_s = A(T_2(N_G(θ0))) − A(Opt(T_2(θ0)))` is reported at strictly matched `K=2`, with `K=3` (`round03`) separate.",
        "",
        "### 1a. Overall, Negation Slices, and Seed-3 Overfitting Check",
        "",
    ]

    for k_tag, k_num in (("K=2", 2), ("K=3", 3)):
        k_data = b1["aggregate"][k_tag]
        tk_name = f"T{k_num}_theta0"
        tk_base = k_data["baselines"][tk_name]
        ng_base = k_data["baselines"]["NG_theta0"]
        t2ng_base = k_data["baselines"]["T2_NG_theta0"]

        L.append(f"#### `attn640` (`{k_tag}`)")
        L.append("")
        if k_num == 2:
            L.append("| Method | Dev (872) | Dev Neg (200) | Test* (1,821) | Test* Neg (371) | `Δ_s` Dev (`T2(NG)−L2N`) | `Δ_s` Dev Neg | Seed-3 Dev Acc `[0, 100, 200, 400, 600, 1000]` | Seed-3 Dev CE `[0→200→1000]` |")
            L.append("|---|---|---|---|---|---|---|---|---|")
        else:
            L.append("| Method | Dev (872) | Dev Neg (200) | Test* (1,821) | Test* Neg (371) | Gap vs `N_G(θ0)` Dev | Gap vs `N_G(θ0)` Dev Neg | Seed-3 Dev Acc `[0, 100, 200, 400, 600, 1000]` | Seed-3 Dev CE `[0→200→1000]` |")
            L.append("|---|---|---|---|---|---|---|---|---|")

        L.append(
            f"| `N_G(θ0)` (ref) | {_fmt_ms(ng_base['dev']['acc'])} | {_fmt_ms(ng_base['dev_neg']['acc'])} | "
            f"{_fmt_ms(ng_base['test']['acc'])} | {_fmt_ms(ng_base['test_neg']['acc'])} | — | — | — | — |"
        )
        L.append(
            f"| `{CKPT_LABELS[tk_name]}` (init) | {_fmt_ms(tk_base['dev']['acc'])} | {_fmt_ms(tk_base['dev_neg']['acc'])} | "
            f"{_fmt_ms(tk_base['test']['acc'])} | {_fmt_ms(tk_base['test_neg']['acc'])} | — | — | — | — |"
        )
        if k_num == 2:
            L.append(
                f"| `T_2(N_G(θ0))` (ref) | {_fmt_ms(t2ng_base['dev']['acc'])} | {_fmt_ms(t2ng_base['dev_neg']['acc'])} | "
                f"{_fmt_ms(t2ng_base['test']['acc'])} | {_fmt_ms(t2ng_base['test_neg']['acc'])} | — | — | — | — |"
            )

        for lam in LAMBDAS:
            g = k_data["l2sp_grid"][f"lam={lam:g}"]
            sl = g["slices"]
            s3c = g["seed3_dev_curve"]
            s3_accs = "→".join(f"{s3c[str(st)]['acc']:.3f}" for st in CURVE_STEPS)
            s3_ces = f"{s3c['0']['ce']:.3f}→{s3c['200']['ce']:.3f}→{s3c['1000']['ce']:.3f}"
            if k_num == 2:
                c5 = _fmt_ms(g["delta_s_k2"]["dev"], signed=True)
                c6 = _fmt_ms(g["delta_s_k2"]["dev_neg"], signed=True)
            else:
                c5 = _fmt_ms(g["gap_vs_NG_theta0"]["dev"], signed=True)
                c6 = _fmt_ms(g["gap_vs_NG_theta0"]["dev_neg"], signed=True)
            tag = "Std AdamW (`λ=0`)" if lam == 0.0 else f"L2-SP Plain (`λ={lam:g}`)"
            L.append(
                f"| {tag} | {_fmt_ms(sl['dev']['acc'])} | {_fmt_ms(sl['dev_neg']['acc'])} | "
                f"{_fmt_ms(sl['test']['acc'])} | {_fmt_ms(sl['test_neg']['acc'])} | "
                f"{c5} | {c6} | `{s3_accs}` | `{s3_ces}` |"
            )
        L.append("")

    L += [
        "### 1b. 48 In-Vocab Minimal Pairs & Unnegated Base Margin (`mean |z_pos - z_neg|`)",
        "",
    ]
    for k_tag, k_num in (("K=2", 2), ("K=3", 3)):
        k_data = b1["aggregate"][k_tag]
        tk_name = f"T{k_num}_theta0"
        tk_mp = k_data["baselines"][tk_name]["minimal_pairs"]
        L.append(f"#### `attn640` Minimal Pairs (`{k_tag}`)")
        L.append("")
        L.append("| Method | Overall Flip | Overall DirFlip | Overall AlignedΔ | (a) Adj-Pos Flip / Δlogit | Mean `|z_unneg|` |")
        L.append("|---|---|---|---|---|---|")
        L.append(
            f"| `{CKPT_LABELS[tk_name]}` (init) | {_fmt_ms(tk_mp['overall']['flip_rate'], 3)} | "
            f"{_fmt_ms(tk_mp['overall']['dir_flip_rate'], 3)} | {_fmt_ms(tk_mp['overall']['aligned_logit_shift'], 3, signed=True)} | "
            f"{tk_mp['a_adj_pos']['flip_rate']['mean']:.3f} / {tk_mp['a_adj_pos']['logit_diff_shift']['mean']:+.2f} | "
            f"{_fmt_ms(tk_mp['overall']['mean_abs_unneg_margin'], 3)} |"
        )
        for lam in LAMBDAS:
            mp = k_data["l2sp_grid"][f"lam={lam:g}"]["minimal_pairs"]
            ov = mp["overall"]
            ap = mp["a_adj_pos"]
            tag = "Std AdamW (`λ=0`)" if lam == 0.0 else f"L2-SP Plain (`λ={lam:g}`)"
            L.append(
                f"| {tag} | {_fmt_ms(ov['flip_rate'], 3)} | {_fmt_ms(ov['dir_flip_rate'], 3)} | "
                f"{_fmt_ms(ov['aligned_logit_shift'], 3, signed=True)} | "
                f"{ap['flip_rate']['mean']:.3f} / {ap['logit_diff_shift']['mean']:+.2f} | "
                f"{_fmt_ms(ov['mean_abs_unneg_margin'], 3)} |"
            )
        L.append("")

    L += [
        "---",
        "",
        "## Block 2: Three Missing Diagnostics from Saved Checkpoints / JSONs",
        "",
        "### 2a. Exploratory `test*` Negation (`n=371`) Under Confound-Free Attention Ablations",
        "",
        "| Checkpoint | Normal | Uniform `1/L` | `pos_emb = 0` | `use_attn = False` | Drop `Normal − Uniform` | Drop `Normal − pos=0` | Drop `Normal − Off` |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cname in CKPT_ORDER:
        ab = b2a[cname]
        dr = ab["drops_from_normal"]
        L.append(
            f"| {CKPT_LABELS[cname]} | {_fmt_ms(ab['normal']['acc'])} | {_fmt_ms(ab['uniform']['acc'])} | "
            f"{_fmt_ms(ab['pos_zero']['acc'])} | {_fmt_ms(ab['off']['acc'])} | "
            f"{_fmt_ms(dr['uniform'], signed=True)} | {_fmt_ms(dr['pos_zero'], signed=True)} | {_fmt_ms(dr['off'], signed=True)} |"
        )
    L += [
        "",
        "### 2b. Minimal-Pair Base Margin Inflation (`mean |z_unneg|` vs. `AlignedΔ`)",
        "",
        "| Checkpoint | Mean `|z_unneg|` | Mean `|z_neg|` | Overall AlignedΔ | Overall Flip | Overall DirFlip | Base Pol. Acc |",
        "|---|---|---|---|---|---|---|",
    ]
    for cname in CKPT_ORDER:
        m = b2b[cname]
        L.append(
            f"| {CKPT_LABELS[cname]} | {_fmt_ms(m['mean_abs_unneg_margin'], 3)} | {_fmt_ms(m['mean_abs_neg_margin'], 3)} | "
            f"{_fmt_ms(m['aligned_logit_shift'], 3, signed=True)} | {_fmt_ms(m['flip_rate'], 3)} | "
            f"{_fmt_ms(m['dir_flip_rate'], 3)} | {_fmt_ms(m['base_pol_acc'], 3)} |"
        )
    L += [
        "",
        "### 2c. Low-Data Early-Stop Step `g*` (Best Dev CE Among `[0, 50, 100, 200, 400, 600, 1000]`)",
        "",
        "| Rung / Config | `N=128` (`Num` / `LLM→Num`) | `N=256` (`Num` / `LLM→Num`) | `N=512` (`Num` / `LLM→Num`) | `N=1024` (`Num` / `LLM→Num`) | `N=2048` (`Num` / `LLM→Num`) |",
        "|---|---|---|---|---|---|",
    ]
    for ckey, c in b2c.items():
        cells = []
        for n_str in ("128", "256", "512", "1024", "2048"):
            bn = c["by_N"][n_str]
            gn = bn["num_only_gstar"]
            gl = bn["llm_then_num_gstar"]
            cells.append(f"`{gn['mean']:.0f}±{gn['sd']:.0f}` / `{gl['mean']:.0f}±{gl['sd']:.0f}`")
        L.append(f"| {c['label']} | " + " | ".join(cells) + " |")
    L += [
        "",
        "---",
        "",
        "## Block 3: SGD+Momentum(0.9) vs. AdamW Mechanistic Unit-Survival Check (`results/main/`, `mlp`, `G=1,000`)",
        "",
        "Edge case note: on Seed 3 at `K=2`, neither round 1 nor round 2 was accepted (`T_2(θ0) == θ0`, `0` edited units), so we report `K=2` across both all `5` seeds and the `4` edited seeds (`{0, 1, 2, 4}`), alongside `K=10` (all `5` seeds have `2` edited LLM lexicon units with `‖W1[j]‖₂ ∈ [6.7, 12.5]`).",
        "",
        "| Setting | Optimizer | Dev Acc | Test (main) Acc | H3 Dev Ret. | Top-2 LLM `W1` Cos / Norm Ratio | Rest-14 `W1` Cos / Norm Ratio | `W2` Full Cos / Logit-Diff Cos | Top-2 `W2` Col Cos / Norm Ratio |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def _add_b3_rows(label: str, agg: dict) -> None:
        for opt_key, opt_lab in (("adamw", "AdamW (`3e-4, wd=0.01`)"), ("sgd_mom", "SGD+Mom (`0.03, wd=0.01`)")):
            o = agg[opt_key]
            sv = o["survival"]
            L.append(
                f"| {label} | {opt_lab} | {_fmt_ms(o['dev_acc'])} | {_fmt_ms(o['test_acc'])} | "
                f"{100 * o['dev_retention']['mean']:.1f}%±{100 * o['dev_retention']['sd']:.1f}% | "
                f"{sv['w1_top2_cos_mean']['mean']:.3f}±{sv['w1_top2_cos_mean']['sd']:.3f} / {sv['w1_top2_norm_ratio_mean']['mean']:.3f}±{sv['w1_top2_norm_ratio_mean']['sd']:.3f} | "
                f"{sv['w1_rest14_cos_mean']['mean']:.3f}±{sv['w1_rest14_cos_mean']['sd']:.3f} / {sv['w1_rest14_norm_ratio_mean']['mean']:.3f}±{sv['w1_rest14_norm_ratio_mean']['sd']:.3f} | "
                f"{sv['w2_full_cos']['mean']:.3f}±{sv['w2_full_cos']['sd']:.3f} / {sv['w2_logit_diff_cos']['mean']:.3f}±{sv['w2_logit_diff_cos']['sd']:.3f} | "
                f"{sv['w2_top2_col_cos_mean']['mean']:.3f}±{sv['w2_top2_col_cos_mean']['sd']:.3f} / {sv['w2_top2_col_norm_ratio_mean']['mean']:.3f}±{sv['w2_top2_col_norm_ratio_mean']['sd']:.3f} |"
            )

    _add_b3_rows("`K=2` (all 5 seeds)", b3["K=2"]["aggregate_all5"])
    _add_b3_rows("`K=2` (4 edited: 0,1,2,4)", b3["K=2"]["aggregate_edited"])
    _add_b3_rows("`K=10` (all 5 seeds)", b3["K=10"]["aggregate_all5"])
    L.append("")

    # Also add compact per-seed K=2 vs K=10 note for Seed 3
    s3_k2_aw = b3["K=2"]["per_seed"]["3"]["adamw"]["survival"]
    s3_k2_sg = b3["K=2"]["per_seed"]["3"]["sgd_mom"]["survival"]
    L += [
        f"Seed 3 `K=2` (`T_2 == θ0`, top-2 norms `{s3_k2_aw['top2_init_w1_norms'][0]:.3f}, {s3_k2_aw['top2_init_w1_norms'][1]:.3f}`): "
        f"AdamW top-2 `W1` cos=`{s3_k2_aw['w1_top2_cos_mean']:.3f}`, norm ratio=`{s3_k2_aw['w1_top2_norm_ratio_mean']:.3f}`; "
        f"SGD+Mom top-2 `W1` cos=`{s3_k2_sg['w1_top2_cos_mean']:.3f}`, norm ratio=`{s3_k2_sg['w1_top2_norm_ratio_mean']:.3f}`.",
        "",
    ]

    return "\n".join(L)


def main() -> None:
    t0 = time.perf_counter()
    if not str(PROTOCOL.get("status", "")).startswith("FROZEN"):
        sys.exit("refusing to touch test data: protocol.json status is not FROZEN")

    d = data.load(include_test=True)
    test_texts = pd.read_csv(ROOT / "data" / "processed" / "test_HIDDEN.csv").text.tolist()

    print("Running Block 1 & Block 2a/2b (attn640)...")
    block1, block2_attn = run_block1_and_block2_attn(d, test_texts)

    print("Running Block 2c (ext_low_data g*)...")
    block2c = run_block2c_low_data_gstar()

    print("Running Block 3 (main MLP SGD+Mom vs AdamW unit survival)...")
    block3 = run_block3_sgd_vs_adamw(d)

    out = {
        "metadata": {
            "script": "scripts/ext_final_micro_checks.py",
            "sd_convention": "sample_sd_ddof1",
            "wall_s": float(time.perf_counter() - t0),
        },
        "block1_attn640_l2sp": block1,
        "block2_diagnostics": {
            "test_neg_ablations": block2_attn["test_neg_ablations"],
            "minimal_pair_base_margins": block2_attn["minimal_pair_base_margins"],
            "low_data_gstar": block2c,
        },
        "block3_sgd_vs_adamw": block3,
    }

    OUT_JSON.write_text(json.dumps(out, indent=1))
    md = render_markdown(out)
    OUT_MD.write_text(md)
    print(f"Wrote {OUT_JSON} and {OUT_MD} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
