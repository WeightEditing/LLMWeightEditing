"""$0 CPU Control: Zero-Centered L2 vs. Full L2-SP vs. Circuit-Only L2-SP on attn640 (Seeds 0-7).

Compares four regimes on LLM -> Num (from saved T_2(theta0) and T_3(theta0)) plus matched
Num only (from theta0) across all 8 saved attn640 seeds (s0-7), using the exact same
decoupled post-step shrinkage formula and deterministic batch order (10000 + seed, G=1,000,
lr=3e-4) as scripts/ext_final_micro_checks.py:
  (a) std_adamw: Standard AdamW baseline (wd=0)
  (b) l2_zero_{0.1,1,5}: Zero-centered L2 (theta_anchor = 0, lambda in {0.1, 1.0, 5.0})
  (c) l2sp_full_5: Full L2-SP (theta_anchor = T_K(theta0) or theta0 for Num only, lambda=5.0)
  (d1) l2sp_circ_zero5: Circuit-only L2-SP (lambda=5.0 -> anchor on pos_emb, W_Q, W_K, W_V;
                        lambda=5.0 -> 0 on E, b1, W2, b2)
  (d2) l2sp_circ_free0: Circuit-only L2-SP (lambda=5.0 -> anchor on pos_emb, W_Q, W_K, W_V;
                        lambda=0.0 on E, b1, W2, b2)

Outputs:
  - results/ext_optimizers/attn640_l2_vs_l2sp.json
  - results/ext_optimizers/attn640_l2_vs_l2sp.md

Usage:
  .venv/bin/python scripts/ext_attn_l2_control.py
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

from scripts.ext_attn_circuit_probe import (  # noqa: E402
    NEG,
    build_minimal_pairs,
    compute_dev_neg_attn_mass,
    eval_logits_acc_ce,
    forward_mode,
)
from scripts.ext_final_micro_checks import (  # noqa: E402
    ATTN640_KEY_MAP,
    ATTN_DIR,
    ATTN_SEEDS,
    _fmt_ms,
    _ms,
    eval_min_pairs_with_margin,
)
from src import attn_model, data  # noqa: E402
from src.model import get_params, to_module, train_adamw  # noqa: E402

PROTOCOL = json.load(open(ROOT / "protocol.json"))
OUT_DIR = ROOT / "results" / "ext_optimizers"
OUT_JSON = OUT_DIR / "attn640_l2_vs_l2sp.json"
OUT_MD = OUT_DIR / "attn640_l2_vs_l2sp.md"
MICRO_JSON = ROOT / "results" / "final_micro_checks.json"

ROUTING_PKEYS = frozenset({"pos_emb", "W_Q", "W_K", "W_V"})
READOUT_PKEYS = frozenset({"E", "b1", "W2", "b2"})

REGIMES = [
    ("std_adamw", "Std AdamW (wd=0)"),
    ("l2_zero_0.1", "Zero-L2 (lam=0.1)"),
    ("l2_zero_1", "Zero-L2 (lam=1.0)"),
    ("l2_zero_5", "Zero-L2 (lam=5.0)"),
    ("l2sp_full_5", "Full L2-SP (lam=5.0)"),
    ("l2sp_circ_zero5", "Circuit L2-SP (5/zero-5)"),
    ("l2sp_circ_free0", "Circuit L2-SP (5/free-0)"),
]


def train_attn640_shrinkage(
    p0: dict,
    X: np.ndarray,
    M: np.ndarray,
    y: np.ndarray,
    G: int,
    lr: float,
    seed: int,
    lam_by_pkey: dict[str, float],
    anchor_by_pkey: dict[str, np.ndarray],
    batch_size: int = 64,
) -> tuple[dict, dict]:
    """Deterministic AdamW (wd=0) + per-tensor decoupled shrinkage theta <- theta - lr*lam*(theta - anchor)."""
    m = to_module(p0, arch="attn640")
    named = dict(m.named_parameters())
    assert set(named.keys()) == set(ATTN640_KEY_MAP.keys())
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)

    shrink_specs: list[tuple[torch.nn.Parameter, float, torch.Tensor]] = []
    for pname, p in named.items():
        pkey = ATTN640_KEY_MAP[pname]
        lam = float(lam_by_pkey.get(pkey, 0.0))
        if lam > 0.0:
            anc = torch.from_numpy(np.asarray(anchor_by_pkey[pkey], dtype=np.float32))
            shrink_specs.append((p, lam, anc))

    Xt = torch.from_numpy(X)
    Mt = torch.from_numpy(M)
    yt = torch.from_numpy(y.astype(np.int64))
    g = torch.Generator().manual_seed(10_000 + seed)
    n = len(y)
    perm, pos = torch.randperm(n, generator=g), 0

    t0 = time.perf_counter()
    for _ in range(1, G + 1):
        if pos + batch_size > n:
            perm, pos = torch.randperm(n, generator=g), 0
        idx = perm[pos:pos + batch_size]
        pos += batch_size

        loss = F.cross_entropy(m(Xt[idx], Mt[idx]), yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

        if shrink_specs:
            with torch.no_grad():
                for p, lam, anc in shrink_specs:
                    p.add_(p - anc, alpha=-lr * lam)

    return get_params(m), {"steps": G, "wall_s": time.perf_counter() - t0}


def build_shrink_config(regime: str, anchor_src: dict) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Return per-tensor lambda and anchor arrays for a given regularization regime."""
    zeros = {k: np.zeros_like(v, dtype=np.float32) for k, v in anchor_src.items()}
    if regime == "std_adamw":
        return {k: 0.0 for k in anchor_src}, zeros
    if regime.startswith("l2_zero_"):
        lam = float(regime.split("_")[-1])
        return {k: lam for k in anchor_src}, zeros
    if regime == "l2sp_full_5":
        return {k: 5.0 for k in anchor_src}, anchor_src
    if regime == "l2sp_circ_zero5":
        lams = {k: 5.0 for k in anchor_src}
        ancs = {k: (anchor_src[k] if k in ROUTING_PKEYS else zeros[k]) for k in anchor_src}
        return lams, ancs
    if regime == "l2sp_circ_free0":
        lams = {k: (5.0 if k in ROUTING_PKEYS else 0.0) for k in anchor_src}
        ancs = {k: (anchor_src[k] if k in ROUTING_PKEYS else zeros[k]) for k in anchor_src}
        return lams, ancs
    raise ValueError(f"Unknown regime {regime!r}")


def evaluate_checkpoint(
    p: dict,
    slices: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    dev_neg_toks: list[list[str]],
    pairs: list[dict],
    Xu: np.ndarray,
    Mu: np.ndarray,
    Xn: np.ndarray,
    Mn: np.ndarray,
) -> dict:
    """Compute all required accuracy, CE, negation-mass, minimal-pair, and ablation metrics."""
    sl_norm = {}
    for sp, (Xsp, Msp, ysp) in slices.items():
        z_n, _ = forward_mode(p, Xsp, Msp, mode="normal")
        sl_norm[sp] = eval_logits_acc_ce(z_n, ysp)

    unif_drops = {}
    for sp in ("dev", "dev_neg", "test", "test_neg"):
        Xsp, Msp, ysp = slices[sp]
        z_u, _ = forward_mode(p, Xsp, Msp, mode="uniform")
        acc_u = eval_logits_acc_ce(z_u, ysp)["acc"]
        unif_drops[sp] = float(sl_norm[sp]["acc"] - acc_u)

    Xd_neg, Md_neg, _ = slices["dev_neg"]
    dn_attn = compute_dev_neg_attn_mass(p, Xd_neg, Md_neg, dev_neg_toks)
    mp = eval_min_pairs_with_margin(p, pairs, Xu, Mu, Xn, Mn, mode="normal")
    mp_ov = mp["overall"]
    mp_att = mp["attn_mass"]["overall"]

    return {
        "slices": sl_norm,
        "uniform_drop": unif_drops,
        "dev_neg_attn": {
            "neg_to_sent_mass": float(dn_attn["neg_to_sent_mass"]),
            "sent_to_neg_mass": float(dn_attn["sent_to_neg_mass"]),
            "uniform_sent_baseline": float(dn_attn["uniform_sent_baseline"]),
        },
        "minimal_pairs": {
            "flip_rate": float(mp_ov["flip_rate"]),
            "dir_flip_rate": float(mp_ov["dir_flip_rate"]),
            "aligned_logit_shift": float(mp_ov["aligned_logit_shift"]),
            "mean_abs_unneg_margin": float(mp_ov["mean_abs_unneg_margin"]),
            "neg_to_sent_mass": float(mp_att["neg_to_sent"]),
        },
    }


def aggregate_records(
    recs: dict[str, dict],
    t2_ng_evals: dict[str, dict] | None = None,
    matched_num_recs: dict[str, dict] | None = None,
    std_num_recs: dict[str, dict] | None = None,
) -> dict:
    """Aggregate metrics across seeds 0-7 (sample SD, ddof=1)."""
    skeys = [str(s) for s in ATTN_SEEDS]
    slices_agg = {
        sp: {m: _ms([recs[s]["slices"][sp][m] for s in skeys]) for m in ("acc", "ce")}
        for sp in ("dev", "dev_neg", "test", "test_neg")
    }
    unif_agg = {
        sp: _ms([recs[s]["uniform_drop"][sp] for s in skeys])
        for sp in ("dev", "dev_neg", "test", "test_neg")
    }
    attn_agg = {
        k: _ms([recs[s]["dev_neg_attn"][k] for s in skeys])
        for k in ("neg_to_sent_mass", "sent_to_neg_mass", "uniform_sent_baseline")
    }
    mp_agg = {
        k: _ms([recs[s]["minimal_pairs"][k] for s in skeys])
        for k in ("flip_rate", "dir_flip_rate", "aligned_logit_shift", "mean_abs_unneg_margin", "neg_to_sent_mass")
    }
    out = {
        "slices": slices_agg,
        "uniform_drop": unif_agg,
        "dev_neg_attn": attn_agg,
        "minimal_pairs": mp_agg,
        "seed3": {
            "dev_acc": recs["3"]["slices"]["dev"]["acc"],
            "dev_ce": recs["3"]["slices"]["dev"]["ce"],
            "dev_neg_acc": recs["3"]["slices"]["dev_neg"]["acc"],
        },
    }
    if t2_ng_evals is not None:
        out["delta_s_k2"] = {
            sp: _ms([t2_ng_evals[s]["slices"][sp]["acc"] - recs[s]["slices"][sp]["acc"] for s in skeys])
            for sp in ("dev", "dev_neg", "test", "test_neg")
        }
    if matched_num_recs is not None:
        out["gap_vs_matched_num"] = {
            sp: _ms([recs[s]["slices"][sp]["acc"] - matched_num_recs[s]["slices"][sp]["acc"] for s in skeys])
            for sp in ("dev", "dev_neg", "test", "test_neg")
        }
    if std_num_recs is not None:
        out["gap_vs_std_num"] = {
            sp: _ms([recs[s]["slices"][sp]["acc"] - std_num_recs[s]["slices"][sp]["acc"] for s in skeys])
            for sp in ("dev", "dev_neg", "test", "test_neg")
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    if not str(PROTOCOL.get("status", "")).startswith("FROZEN"):
        sys.exit("refusing to touch test data: protocol.json status is not FROZEN")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(ATTN_DIR / "config.json"))
    G, lr, wd, batch_size = int(cfg["G"]), float(cfg["lr"]), float(cfg["wd"]), int(cfg["batch_size"])
    assert abs(wd) < 1e-12 and G == 1000 and abs(lr - 3e-4) < 1e-12

    d = data.load(include_test=True)
    test_texts = pd.read_csv(ROOT / "data" / "processed" / "test_HIDDEN.csv").text.tolist()
    vocab = attn_model.build_vocab(d["features"], d["pool_text"], n_words=640)
    Xp, Mp = attn_model.encode(d["pool_text"], vocab)
    Xd, Md = attn_model.encode(d["dev_text"], vocab)
    Xt, Mt = attn_model.encode(test_texts, vocab)
    yp, yd, yt = d["y_pool"], d["y_dev"], d["y_test"]

    neg_dev = np.array([any(t in NEG for t in data.analyzer(s)) for s in d["dev_text"]])
    neg_test = np.array([any(t in NEG for t in data.analyzer(s)) for s in test_texts])
    assert int(neg_dev.sum()) == 200
    assert int(neg_test.sum()) == 371
    dev_neg_toks = [attn_model.raw_tokens(s) for s, flag in zip(d["dev_text"], neg_dev) if flag]

    slices = {
        "dev": (Xd, Md, yd),
        "dev_neg": (Xd[neg_dev], Md[neg_dev], yd[neg_dev]),
        "test": (Xt, Mt, yt),
        "test_neg": (Xt[neg_test], Mt[neg_test], yt[neg_test]),
    }

    pairs = build_minimal_pairs(vocab)
    Xu, Mu = attn_model.encode([p["unneg"] for p in pairs], vocab)
    Xn, Mn = attn_model.encode([p["neg"] for p in pairs], vocab)

    # Load saved checkpoints and verify N_G(theta0) replay
    ckpts: dict[int, dict[str, dict]] = {}
    t2_ng_evals: dict[str, dict] = {}
    for s in ATTN_SEEDS:
        sd = ATTN_DIR / f"seed{s}"
        th0 = dict(np.load(sd / "theta0.npz"))
        ng = dict(np.load(sd / "num_only.npz"))
        t2 = dict(np.load(sd / "llm_from_init" / "round02_params.npz"))
        t3 = dict(np.load(sd / "llm_from_init" / "round03_params.npz"))
        t2_ng = dict(np.load(sd / "llm_after_num" / "round02_params.npz"))

        ng_rep, _ = train_adamw(th0, Xp, yp, G, lr, wd, s, batch_size=batch_size, M=Mp, arch="attn640")
        rdiff = max(float(np.abs(ng_rep[k] - ng[k]).max()) for k in ng)
        assert rdiff < 1e-5, f"seed {s} replay diff {rdiff:.3e}"

        ckpts[s] = {"theta0": th0, "num_only": ng, "T2": t2, "T3": t3, "T2_NG": t2_ng}
        t2_ng_evals[str(s)] = evaluate_checkpoint(t2_ng, slices, dev_neg_toks, pairs, Xu, Mu, Xn, Mn)

    per_seed: dict[str, dict[str, dict]] = {}
    aggregate: dict[str, dict[str, dict]] = {}

    for reg_key, reg_label in REGIMES:
        per_seed[reg_key] = {"num_only": {}, "K=2": {}, "K=3": {}}
        for s in ATTN_SEEDS:
            sk = str(s)
            # 1. Matched Num only (from theta0)
            th0 = ckpts[s]["theta0"]
            lams_n, ancs_n = build_shrink_config(reg_key, th0)
            p_num, _ = train_attn640_shrinkage(th0, Xp, Mp, yp, G, lr, s, lams_n, ancs_n, batch_size)
            if reg_key == "std_adamw":
                diff = max(float(np.abs(p_num[k] - ckpts[s]["num_only"][k]).max()) for k in p_num)
                assert diff < 1e-6, f"std_adamw Num only diff {diff:.3e}"
            per_seed[reg_key]["num_only"][sk] = evaluate_checkpoint(
                p_num, slices, dev_neg_toks, pairs, Xu, Mu, Xn, Mn
            )

            # 2. LLM -> Num from T_2(theta0) and T_3(theta0)
            for k_tag, tk_key in (("K=2", "T2"), ("K=3", "T3")):
                tk = ckpts[s][tk_key]
                lams_l, ancs_l = build_shrink_config(reg_key, tk)
                p_l2n, _ = train_attn640_shrinkage(tk, Xp, Mp, yp, G, lr, s, lams_l, ancs_l, batch_size)
                per_seed[reg_key][k_tag][sk] = evaluate_checkpoint(
                    p_l2n, slices, dev_neg_toks, pairs, Xu, Mu, Xn, Mn
                )

        std_num_recs = per_seed["std_adamw"]["num_only"]
        cur_num_recs = per_seed[reg_key]["num_only"]
        aggregate[reg_key] = {
            "label": reg_label,
            "num_only": aggregate_records(cur_num_recs, std_num_recs=std_num_recs),
            "K=2": aggregate_records(
                per_seed[reg_key]["K=2"],
                t2_ng_evals=t2_ng_evals,
                matched_num_recs=cur_num_recs,
                std_num_recs=std_num_recs,
            ),
            "K=3": aggregate_records(
                per_seed[reg_key]["K=3"],
                matched_num_recs=cur_num_recs,
                std_num_recs=std_num_recs,
            ),
        }

    # Exact cross-check against existing 8-seed metrics in results/final_micro_checks.json
    if MICRO_JSON.exists():
        micro = json.load(open(MICRO_JSON))
        for k_tag in ("K=2", "K=3"):
            for reg_key, lam_key in (("std_adamw", "lam=0"), ("l2sp_full_5", "lam=5")):
                ref = micro["block1_attn640_l2sp"]["aggregate"][k_tag]["l2sp_grid"][lam_key]
                got = aggregate[reg_key][k_tag]
                for sp in ("dev", "dev_neg", "test", "test_neg"):
                    for met in ("acc", "ce"):
                        d_mean = abs(got["slices"][sp][met]["mean"] - ref["slices"][sp][met]["mean"])
                        assert d_mean < 1e-7, f"Mismatch {reg_key} {k_tag} {sp} {met}: {d_mean}"
                assert abs(got["minimal_pairs"]["dir_flip_rate"]["mean"] - ref["minimal_pairs"]["overall"]["dir_flip_rate"]["mean"]) < 1e-7
                assert abs(got["minimal_pairs"]["aligned_logit_shift"]["mean"] - ref["minimal_pairs"]["overall"]["aligned_logit_shift"]["mean"]) < 1e-7
                assert abs(got["minimal_pairs"]["mean_abs_unneg_margin"]["mean"] - ref["minimal_pairs"]["overall"]["mean_abs_unneg_margin"]["mean"]) < 1e-7
        print("Verified exact (<1e-7) reproduction of std_adamw and l2sp_full_5 metrics in final_micro_checks.json.")

    out = {
        "metadata": {
            "script": "scripts/ext_attn_l2_control.py",
            "dir": str(ATTN_DIR.relative_to(ROOT)),
            "seeds": ATTN_SEEDS,
            "sd_convention": "sample_sd_ddof1",
            "hyperparams": {"G": G, "lr": lr, "wd_adamw": 0.0, "batch_size": batch_size},
            "routing_tensors": sorted(ROUTING_PKEYS),
            "readout_tensors": sorted(READOUT_PKEYS),
            "wall_s": float(time.perf_counter() - t0),
        },
        "t2_ng_baseline": aggregate_records(t2_ng_evals),
        "aggregate": aggregate,
        "per_seed": per_seed,
    }
    OUT_JSON.write_text(json.dumps(out, indent=1))

    # Build concise Markdown summary
    L = [
        "# `attn640` Zero-Centered L2 vs. Full L2-SP vs. Circuit-Only L2-SP Control (Seeds 0–7, `$0` CPU)",
        "",
        "All regimes use deterministic AdamW (`wd = 0`, `lr = 3e-4`, `G = 1,000`, `batch_size = 64`, batch seed `10000 + seed`) "
        "followed by identical decoupled shrinkage `θ <- θ - lr * λ * (θ - θ_anchor)`. "
        "`Full L2-SP` sets `λ = 5.0` toward `T_K(θ0)` (or `θ0` for `Num only`). "
        "`Circuit L2-SP (5/zero-5)` anchors routing tensors (`pos_emb, W_Q, W_K, W_V`) toward `T_K(θ0)` (`λ = 5.0`) and shrinks readout/embeddings (`E, b1, W2, b2`) toward `0` (`λ = 5.0`). "
        "`Circuit L2-SP (5/free-0)` anchors routing tensors toward `T_K(θ0)` (`λ = 5.0`) and leaves `E, b1, W2, b2` unpenalized (`λ = 0`).",
        "",
    ]

    for k_tag in ("K=2", "K=3"):
        L += [
            f"## LLM → Num (`{k_tag}`, n = 8 seeds 0–7)",
            "",
            "| Regime | Dev Acc (872) | Dev CE | Dev Neg (200) | Test* Acc (1,821) | Test* Neg (371) | "
            + ("`Δ_s` Dev | " if k_tag == "K=2" else "Gap vs Matched Num Dev | ")
            + "Seed-3 Dev Acc (CE) | `|z_unneg|` | `AlignedΔ` | `DirFlip` | `neg→sent` (`dev_neg`) | `Unif 1/L` Drop (`dev_neg` / `test*_neg`) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for reg_key, _ in REGIMES:
            ag = aggregate[reg_key][k_tag]
            sl = ag["slices"]
            mp = ag["minimal_pairs"]
            unif = ag["uniform_drop"]
            col_gap = _fmt_ms(ag["delta_s_k2"]["dev"], signed=True) if k_tag == "K=2" else _fmt_ms(ag["gap_vs_matched_num"]["dev"], signed=True)
            s3 = ag["seed3"]
            L.append(
                f"| {aggregate[reg_key]['label']} | {_fmt_ms(sl['dev']['acc'])} | {_fmt_ms(sl['dev']['ce'])} | "
                f"{_fmt_ms(sl['dev_neg']['acc'])} | {_fmt_ms(sl['test']['acc'])} | {_fmt_ms(sl['test_neg']['acc'])} | "
                f"{col_gap} | {s3['dev_acc']:.4f} ({s3['dev_ce']:.3f}) | "
                f"{_fmt_ms(mp['mean_abs_unneg_margin'], 3)} | {_fmt_ms(mp['aligned_logit_shift'], 3, signed=True)} | "
                f"{_fmt_ms(mp['dir_flip_rate'], 3)} | {_fmt_ms(ag['dev_neg_attn']['neg_to_sent_mass'], 3)} | "
                f"{100*unif['dev_neg']['mean']:+.2f} / {100*unif['test_neg']['mean']:+.2f} pp |"
            )
        L.append("")

    L += [
        "## Matched `Num only` (from `θ0`, n = 8 seeds 0–7)",
        "",
        "| Regime | Dev Acc (872) | Dev CE | Dev Neg (200) | Test* Acc (1,821) | Test* Neg (371) | `|z_unneg|` | `AlignedΔ` | `DirFlip` | `neg→sent` (`dev_neg`) | `Unif 1/L` Drop (`dev_neg` / `test*_neg`) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for reg_key, _ in REGIMES:
        ag = aggregate[reg_key]["num_only"]
        sl = ag["slices"]
        mp = ag["minimal_pairs"]
        unif = ag["uniform_drop"]
        L.append(
            f"| {aggregate[reg_key]['label']} | {_fmt_ms(sl['dev']['acc'])} | {_fmt_ms(sl['dev']['ce'])} | "
            f"{_fmt_ms(sl['dev_neg']['acc'])} | {_fmt_ms(sl['test']['acc'])} | {_fmt_ms(sl['test_neg']['acc'])} | "
            f"{_fmt_ms(mp['mean_abs_unneg_margin'], 3)} | {_fmt_ms(mp['aligned_logit_shift'], 3, signed=True)} | "
            f"{_fmt_ms(mp['dir_flip_rate'], 3)} | {_fmt_ms(ag['dev_neg_attn']['neg_to_sent_mass'], 3)} | "
            f"{100*unif['dev_neg']['mean']:+.2f} / {100*unif['test_neg']['mean']:+.2f} pp |"
        )
    L.append("")

    md_text = "\n".join(L)
    OUT_MD.write_text(md_text)
    print(f"\nSaved {OUT_JSON} and {OUT_MD} in {time.perf_counter() - t0:.1f}s\n")
    print(md_text)


if __name__ == "__main__":
    main()
