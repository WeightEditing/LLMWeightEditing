"""Subagent 3 — Low-Data Sample-Efficiency Curve ($0 CPU analysis).

Constructs nested, stratified training pools of size N in {128, 256, 512, 1024, 2048}
from the 2,048 training pool (DATA_SEED=0), strictly containing the fixed 128 feedback
sentences (N=128 is the feedback set itself; N=2048 is the full pool).

Across:
  - logreg (Neon s0-4, K=2)
  - mlp (Claude main s0-4, K=2 & K=10; Neon pilot s100-102, K=2)
  - deepmlp (Neon s0-4, K=2)
  - attn640 (Neon s0-4, K=2 & K=3)

Trains Num only (from saved theta0) vs LLM->Num (from saved T_K(theta0)) for G=1,000
steps (checkpoints at [0, 50, 100, 200, 400, 600, 1000]), using exact per-rung
hyperparameters and deterministic AdamW training.

Outputs:
  - results/ext_low_data/summary.json
  - results/ext_low_data/tables.md

Usage:
  .venv/bin/python scripts/ext_low_data.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import attn_model, data  # noqa: E402
from src.model import ARCH_HPARAMS, evaluate, init_params, train_adamw  # noqa: E402

PROTOCOL = json.load(open(ROOT / "protocol.json"))
OUT_DIR = ROOT / "results" / "ext_low_data"

POOL_SIZES = [128, 256, 512, 1024, 2048]
CHECKPOINT_STEPS = [0, 50, 100, 200, 400, 600, 1000]
TIE_TOL = 1e-12

# Exact reference values from results/overnight_digest.md (at N=2048, G=1,000) for verification
DIGEST_REF_N2048 = {
    "logreg_neon_k2": {"num_dev": 0.6743, "num_test": 0.6558, "l2n_dev": 0.6924, "l2n_test": 0.6704},
    "mlp_claude_main_k2": {"num_dev": 0.6679, "num_test": 0.6523, "l2n_dev": 0.6819, "l2n_test": 0.6684},
    "mlp_claude_main_k10": {"num_dev": 0.6679, "num_test": 0.6523, "l2n_dev": 0.6766, "l2n_test": 0.6624},
    "mlp_neon_pilot_k2": {"num_dev": 0.6716, "num_test": 0.6498, "l2n_dev": 0.6896, "l2n_test": 0.6681},
    "deepmlp_neon_k2": {"num_dev": 0.6703, "num_test": 0.6498, "l2n_dev": 0.6897, "l2n_test": 0.6728},
    "attn640_neon_k2": {"num_dev": 0.6802, "num_test": 0.6763, "l2n_dev": 0.7129, "l2n_test": 0.6977},
    "attn640_neon_k3": {"num_dev": 0.6802, "num_test": 0.6763, "l2n_dev": 0.7189, "l2n_test": 0.7011},
}

CONFIGS = [
    {
        "key": "logreg_neon_k2",
        "label": "logreg (Neon, s0–4, K=2)",
        "arch": "logreg",
        "dir": ROOT / "results" / "ext_scale_logreg_gemini-4-neon",
        "editor": "gemini-4-neon (medium)",
        "seeds": [0, 1, 2, 3, 4],
        "K": 2,
        "lr": 1e-3,
        "wd": 0.0,
        "G": 1000,
        "batch_size": 64,
        "test_is_exploratory": True,
    },
    {
        "key": "mlp_claude_main_k2",
        "label": "mlp (Claude main, s0–4, K=2)",
        "arch": "mlp",
        "dir": ROOT / "results" / "main",
        "editor": "claude-opus-5-5 (high)",
        "seeds": [0, 1, 2, 3, 4],
        "K": 2,
        "lr": 3e-4,
        "wd": 0.01,
        "G": 1000,
        "batch_size": 64,
        "test_is_exploratory": False,
    },
    {
        "key": "mlp_claude_main_k10",
        "label": "mlp (Claude main, s0–4, K=10)",
        "arch": "mlp",
        "dir": ROOT / "results" / "main",
        "editor": "claude-opus-5-5 (high)",
        "seeds": [0, 1, 2, 3, 4],
        "K": 10,
        "lr": 3e-4,
        "wd": 0.01,
        "G": 1000,
        "batch_size": 64,
        "test_is_exploratory": False,
    },
    {
        "key": "mlp_neon_pilot_k2",
        "label": "mlp (Neon pilot, s100–102, K=2)",
        "arch": "mlp",
        "dir": ROOT / "results" / "pilot_gemini-4-neon",
        "editor": "gemini-4-neon (medium)",
        "seeds": [100, 101, 102],
        "K": 2,
        "lr": 3e-4,
        "wd": 0.01,
        "G": 1000,
        "batch_size": 64,
        "test_is_exploratory": True,
    },
    {
        "key": "deepmlp_neon_k2",
        "label": "deepmlp (Neon, s0–7, K=2)",
        "arch": "deepmlp",
        "dir": ROOT / "results" / "ext_scale_deepmlp_gemini-4-neon",
        "editor": "gemini-4-neon (medium)",
        "seeds": [0, 1, 2, 3, 4, 5, 6, 7],
        "K": 2,
        "lr": 3e-4,
        "wd": 0.01,
        "G": 1000,
        "batch_size": 64,
        "test_is_exploratory": True,
    },
    {
        "key": "attn640_neon_k2",
        "label": "attn640 (Neon, s0–7, K=2)",
        "arch": "attn640",
        "dir": ROOT / "results" / "ext_scale_attn640_gemini-4-neon",
        "editor": "gemini-4-neon (medium)",
        "seeds": [0, 1, 2, 3, 4, 5, 6, 7],
        "K": 2,
        "lr": 3e-4,
        "wd": 0.0,
        "G": 1000,
        "batch_size": 64,
        "test_is_exploratory": True,
    },
    {
        "key": "attn640_neon_k3",
        "label": "attn640 (Neon, s0–7, K=3)",
        "arch": "attn640",
        "dir": ROOT / "results" / "ext_scale_attn640_gemini-4-neon",
        "editor": "gemini-4-neon (medium)",
        "seeds": [0, 1, 2, 3, 4, 5, 6, 7],
        "K": 3,
        "lr": 3e-4,
        "wd": 0.0,
        "G": 1000,
        "batch_size": 64,
        "test_is_exploratory": True,
    },
]


def _target_quota(counts: np.ndarray, n: int) -> np.ndarray:
    """Exact stratified quota matching src/data.py::stratified_sample."""
    quota = np.floor(counts / counts.sum() * n).astype(int)
    for i in np.argsort(-(counts / counts.sum() * n - quota))[: n - quota.sum()]:
        quota[i] += 1
    return quota


def build_nested_pools(
    y_pool: np.ndarray,
    feedback_idx: np.ndarray,
    sizes: list[int] = POOL_SIZES,
    seed: int = data.DATA_SEED,
) -> tuple[dict[int, np.ndarray], dict[int, dict]]:
    """Construct nested stratified subsets containing feedback_idx with assertions."""
    classes, counts = np.unique(y_pool, return_counts=True)
    fb_sorted = np.sort(np.asarray(feedback_idx, dtype=np.int64))
    assert len(fb_sorted) == 128 and len(np.unique(fb_sorted)) == 128
    assert sizes[0] == 128

    q128 = _target_quota(counts, 128)
    fb_counts = np.array([(y_pool[fb_sorted] == c).sum() for c in classes])
    assert np.array_equal(fb_counts, q128), f"feedback counts {fb_counts} != quota {q128}"

    pools: dict[int, np.ndarray] = {128: fb_sorted}
    rng = np.random.default_rng(seed)

    current = fb_sorted.copy()
    for n in sizes[1:]:
        q = _target_quota(counts, n)
        cur_counts = np.array([(y_pool[current] == c).sum() for c in classes])
        need = q - cur_counts
        assert np.all(need >= 0), f"cannot grow from {len(current)} to {n}: need={need}"

        in_cur = np.zeros(len(y_pool), dtype=bool)
        in_cur[current] = True
        added = []
        for c, k_add in zip(classes, need):
            candidates = np.flatnonzero((y_pool == c) & (~in_cur))
            assert len(candidates) >= k_add
            if k_add > 0:
                added.append(rng.choice(candidates, size=int(k_add), replace=False))
        current = np.sort(np.concatenate([current] + added)) if added else current.copy()
        pools[n] = current

    # Verify strict subset nesting, exact sizes, exact class balance, and N=2048 full identity
    fb_set = set(fb_sorted.tolist())
    pool_meta: dict[int, dict] = {}
    for idx_i, n in enumerate(sizes):
        idx_arr = pools[n]
        assert len(idx_arr) == n
        assert len(np.unique(idx_arr)) == n
        assert fb_set.issubset(set(idx_arr.tolist())), f"N={n} missing feedback indices"
        cls_cnt = np.array([(y_pool[idx_arr] == c).sum() for c in classes])
        exp_q = _target_quota(counts, n)
        assert np.array_equal(cls_cnt, exp_q), f"N={n} class balance {cls_cnt} != {exp_q}"
        if idx_i > 0:
            prev_n = sizes[idx_i - 1]
            prev_set = set(pools[prev_n].tolist())
            cur_set = set(idx_arr.tolist())
            assert prev_set < cur_set, f"pool_{prev_n} is not a strict subset of pool_{n}"
        pool_meta[n] = {
            "n": int(n),
            "neg": int(cls_cnt[0]),
            "pos": int(cls_cnt[1]),
            "pos_frac": float(cls_cnt[1] / n),
            "contains_feedback": True,
            "strict_superset_of_prev": idx_i > 0,
        }

    assert np.array_equal(pools[2048], np.arange(len(y_pool))), "N=2048 must equal full pool [0..2047]"
    return pools, pool_meta


def _ms(vals: list[float]) -> dict:
    """Mean and sample SD (ddof=1), matching scripts/analyze.py."""
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "values": [float(x) for x in arr],
    }


def _gap_stats(l2n_vals: list[float], num_vals: list[float]) -> dict:
    diff = np.asarray(l2n_vals, dtype=np.float64) - np.asarray(num_vals, dtype=np.float64)
    n_win = int((diff > TIE_TOL).sum())
    n_loss = int((diff < -TIE_TOL).sum())
    n_tie = int(len(diff) - n_win - n_loss)
    res = _ms(diff.tolist())
    res.update({
        "n_win": n_win,
        "n_tie": n_tie,
        "n_loss": n_loss,
        "n_total": int(len(diff)),
    })
    return res


def _run_adamw_curve(
    p0: dict,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    M_tr: np.ndarray | None,
    G: int,
    lr: float,
    wd: float,
    seed: int,
    batch_size: int,
    arch: str,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    M_dev: np.ndarray | None,
    X_test: np.ndarray,
    y_test: np.ndarray,
    M_test: np.ndarray | None,
) -> tuple[dict, dict]:
    """Run deterministic AdamW and record dev & test metrics at CHECKPOINT_STEPS."""
    def _eval_ckpt(p: dict) -> dict:
        ev_dev = evaluate(p, X_dev, y_dev, M=M_dev, arch=arch)
        ev_test = evaluate(p, X_test, y_test, M=M_test, arch=arch)
        return {
            "dev": {"acc": float(ev_dev["acc"]), "ce": float(ev_dev["ce"])},
            "test": {"acc": float(ev_test["acc"]), "ce": float(ev_test["ce"])},
        }

    p_final, log = train_adamw(
        p0, X_tr, y_tr, G, lr, wd, seed,
        batch_size=batch_size, eval_fn=_eval_ckpt, eval_steps=CHECKPOINT_STEPS,
        M=M_tr, arch=arch,
    )
    curve = [
        {"step": int(st), "dev": pt["dev"], "test": pt["test"]}
        for st, pt in log["curve"]
    ]
    assert [c["step"] for c in curve] == CHECKPOINT_STEPS

    fixed_1000 = dict(curve[-1])
    best_ce_pt = min(curve, key=lambda pt: (pt["dev"]["ce"], -pt["dev"]["acc"], pt["step"]))
    best_acc_pt = max(curve, key=lambda pt: (pt["dev"]["acc"], -pt["dev"]["ce"], -pt["step"]))
    return p_final, {
        "curve": curve,
        "fixed_1000": fixed_1000,
        "best_dev_ce": dict(best_ce_pt),
        "best_dev_acc": dict(best_acc_pt),
    }


def _fmt_ms(d: dict, prec: int = 4, signed: bool = False) -> str:
    fmt = f"{{:{'+' if signed else ''}.{prec}f}} ± {{:.{prec}f}}"
    return fmt.format(d["mean"], d["sd"])


def _fmt_wins(g: dict) -> str:
    if g["n_tie"] > 0:
        return f"{g['n_win']}/{g['n_total']} ({g['n_tie']}T)"
    return f"{g['n_win']}/{g['n_total']}"


def _fmt_step(d: dict) -> str:
    return f"{d['mean']:.0f} ± {d['sd']:.0f}"


def main() -> None:
    t_start = time.perf_counter()
    if not str(PROTOCOL.get("status", "")).startswith("FROZEN"):
        sys.exit("refusing to touch test data: protocol.json status is not FROZEN")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = data.load(include_test=True)
    y_pool = d["y_pool"]
    fb_idx = d["feedback_idx"]

    pools, pool_meta = build_nested_pools(y_pool, fb_idx, POOL_SIZES, seed=data.DATA_SEED)
    print("Nested stratified pools verified:")
    for n in POOL_SIZES:
        pm = pool_meta[n]
        print(f"  N={n:4d}: pos={pm['pos']:4d}, neg={pm['neg']:4d} (pos_frac={pm['pos_frac']:.4f})")

    # Precompute feature encodings for BoW and attn640
    bow_data = {
        "Xp": d["X_pool"], "Mp": None,
        "Xd": d["X_dev"], "Md": None,
        "Xt": d["X_test"], "Mt": None,
    }
    vocab_attn = attn_model.build_vocab(d["features"], d["pool_text"], n_words=640)
    Xp_a, Mp_a = attn_model.encode(d["pool_text"], vocab_attn)
    Xd_a, Md_a = attn_model.encode(d["dev_text"], vocab_attn)
    test_texts = pd.read_csv(ROOT / "data" / "processed" / "test_HIDDEN.csv").text.tolist()
    Xt_a, Mt_a = attn_model.encode(test_texts, vocab_attn)
    attn_data = {
        "Xp": Xp_a, "Mp": Mp_a,
        "Xd": Xd_a, "Md": Md_a,
        "Xt": Xt_a, "Mt": Mt_a,
    }

    # Verify config hyperparameters against src/model.py ARCH_HPARAMS and config.json
    for cfg in CONFIGS:
        hp = ARCH_HPARAMS[cfg["arch"]]
        assert abs(cfg["lr"] - float(hp["lr"])) < 1e-12
        assert abs(cfg["wd"] - float(hp["wd"])) < 1e-12
        assert cfg["G"] == int(hp["G"])
        assert cfg["batch_size"] == int(hp["batch_size"])
        cfg_json = cfg["dir"] / "config.json"
        if cfg_json.exists():
            c = json.load(open(cfg_json))
            assert c["arch"] == cfg["arch"]
            assert abs(float(c["lr"]) - cfg["lr"]) < 1e-12
            assert abs(float(c["wd"]) - cfg["wd"]) < 1e-12
            assert int(c["G"]) == cfg["G"]
            assert int(c["batch_size"]) == cfg["batch_size"]

    # Cache Num only trajectories across identical (dir, seed, N) pairs
    num_only_cache: dict[tuple[str, int, int], dict] = {}
    n2048_replay_diffs: dict[str, list[float]] = {}
    configs_out: dict[str, dict] = {}

    for cfg in CONFIGS:
        key = cfg["key"]
        arch = cfg["arch"]
        seeds = cfg["seeds"]
        K = cfg["K"]
        lr, wd, G, batch_size = cfg["lr"], cfg["wd"], cfg["G"], cfg["batch_size"]
        feats = attn_data if arch == "attn640" else bow_data

        print(f"\nRunning {key} ({cfg['label']}) ...")
        per_N_out: dict[str, dict] = {}
        max_replay_diff_cfg = 0.0

        for n in POOL_SIZES:
            idx = pools[n]
            X_tr = feats["Xp"][idx]
            y_tr = y_pool[idx]
            M_tr = feats["Mp"][idx] if feats["Mp"] is not None else None

            per_seed_n: dict[str, dict] = {}
            for s in seeds:
                sd = cfg["dir"] / f"seed{s}"
                th0 = dict(np.load(sd / "theta0.npz"))
                # Verify saved theta0 matches init_params(s, arch)
                th0_ref = init_params(s, arch=arch)
                th0_diff = max(float(np.abs(th0[k] - th0_ref[k]).max()) for k in th0)
                assert th0_diff < 1e-6, f"{key} seed {s}: theta0 diff {th0_diff:.3e}"

                tk_path = sd / "llm_from_init" / f"round{K:02d}_params.npz"
                tk = dict(np.load(tk_path))

                cache_key = (str(cfg["dir"]), s, n)
                if cache_key not in num_only_cache:
                    p_ng_end, num_res = _run_adamw_curve(
                        th0, X_tr, y_tr, M_tr, G, lr, wd, s, batch_size, arch,
                        feats["Xd"], d["y_dev"], feats["Md"],
                        feats["Xt"], d["y_test"], feats["Mt"],
                    )
                    if n == 2048:
                        ng_saved = dict(np.load(sd / "num_only.npz"))
                        rdiff = max(float(np.abs(p_ng_end[k] - ng_saved[k]).max()) for k in ng_saved)
                        assert rdiff < 1e-5, f"{key} seed {s} N=2048 num_only replay diff {rdiff:.3e}"
                        max_replay_diff_cfg = max(max_replay_diff_cfg, rdiff)
                    num_only_cache[cache_key] = num_res
                else:
                    num_res = num_only_cache[cache_key]

                _, l2n_res = _run_adamw_curve(
                    tk, X_tr, y_tr, M_tr, G, lr, wd, s, batch_size, arch,
                    feats["Xd"], d["y_dev"], feats["Md"],
                    feats["Xt"], d["y_test"], feats["Mt"],
                )
                per_seed_n[str(s)] = {
                    "num_only": num_res,
                    "llm_then_num": l2n_res,
                }

            # Aggregate over seeds for this N
            skeys = [str(s) for s in seeds]
            agg_n: dict[str, dict] = {}
            for regime in ("fixed_1000", "best_dev_ce", "best_dev_acc"):
                agg_n[regime] = {}
                for split in ("dev", "test"):
                    num_accs = [per_seed_n[sk]["num_only"][regime][split]["acc"] for sk in skeys]
                    l2n_accs = [per_seed_n[sk]["llm_then_num"][regime][split]["acc"] for sk in skeys]
                    num_ces = [per_seed_n[sk]["num_only"][regime][split]["ce"] for sk in skeys]
                    l2n_ces = [per_seed_n[sk]["llm_then_num"][regime][split]["ce"] for sk in skeys]
                    agg_n[regime][split] = {
                        "num_only_acc": _ms(num_accs),
                        "llm_then_num_acc": _ms(l2n_accs),
                        "gap_acc": _gap_stats(l2n_accs, num_accs),
                        "num_only_ce": _ms(num_ces),
                        "llm_then_num_ce": _ms(l2n_ces),
                    }
                agg_n[regime]["num_only_step"] = _ms([per_seed_n[sk]["num_only"][regime]["step"] for sk in skeys])
                agg_n[regime]["llm_then_num_step"] = _ms([per_seed_n[sk]["llm_then_num"][regime]["step"] for sk in skeys])

            per_N_out[str(n)] = {
                "per_seed": per_seed_n,
                "aggregate": agg_n,
            }
            fx_d = agg_n["fixed_1000"]["dev"]
            fx_t = agg_n["fixed_1000"]["test"]
            t_tag = "test*" if cfg["test_is_exploratory"] else "test"
            print(
                f"  N={n:4d} [G=1000] dev: Num={fx_d['num_only_acc']['mean']:.4f} "
                f"LLM->Num={fx_d['llm_then_num_acc']['mean']:.4f} "
                f"(gap={fx_d['gap_acc']['mean']:+.4f}, wins={_fmt_wins(fx_d['gap_acc'])}) | "
                f"{t_tag}: Num={fx_t['num_only_acc']['mean']:.4f} "
                f"LLM->Num={fx_t['llm_then_num_acc']['mean']:.4f} "
                f"(gap={fx_t['gap_acc']['mean']:+.4f})"
            )

        # Verify N=2048 fixed G=1000 against results/overnight_digest.md
        ref = DIGEST_REF_N2048[key]
        obs_2048 = per_N_out["2048"]["aggregate"]["fixed_1000"]
        d_num = abs(obs_2048["dev"]["num_only_acc"]["mean"] - ref["num_dev"])
        d_l2n = abs(obs_2048["dev"]["llm_then_num_acc"]["mean"] - ref["l2n_dev"])
        t_num = abs(obs_2048["test"]["num_only_acc"]["mean"] - ref["num_test"])
        t_l2n = abs(obs_2048["test"]["llm_then_num_acc"]["mean"] - ref["l2n_test"])
        assert max(d_num, d_l2n, t_num, t_l2n) < 1e-4, (
            f"{key} N=2048 mismatch vs digest: {(d_num, d_l2n, t_num, t_l2n)}"
        )
        n2048_replay_diffs[key] = max_replay_diff_cfg

        configs_out[key] = {
            "label": cfg["label"],
            "arch": arch,
            "source_dir": str(cfg["dir"].relative_to(ROOT)),
            "editor": cfg["editor"],
            "seeds": seeds,
            "K": K,
            "lr": lr,
            "wd": wd,
            "G": G,
            "batch_size": batch_size,
            "test_is_exploratory": cfg["test_is_exploratory"],
            "n2048_saved_num_only_max_diff": float(max_replay_diff_cfg),
            "per_N": per_N_out,
        }

    summary = {
        "metadata": {
            "script": "scripts/ext_low_data.py",
            "pool_sizes": POOL_SIZES,
            "checkpoint_steps": CHECKPOINT_STEPS,
            "data_seed": data.DATA_SEED,
            "sd_convention": "sample SD (ddof=1), matching scripts/analyze.py",
            "early_stop_criteria": {
                "best_dev_ce": "checkpoint in [0, 50, 100, 200, 400, 600, 1000] minimizing dev cross-entropy",
                "best_dev_acc": "checkpoint in [0, 50, 100, 200, 400, 600, 1000] maximizing dev accuracy",
            },
            "pools_meta": {str(n): pool_meta[n] for n in POOL_SIZES},
            "pool_indices": {str(n): pools[n].tolist() for n in POOL_SIZES},
            "digest_n2048_ref": DIGEST_REF_N2048,
            "n2048_saved_num_only_max_diff": n2048_replay_diffs,
            "wall_s": float(time.perf_counter() - t_start),
        },
        "configs": configs_out,
    }

    summary_path = OUT_DIR / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nWrote {summary_path}")

    # Build compact Markdown tables
    lines = [
        "# Low-Data Sample-Efficiency Curve (`ext_low_data`)",
        "",
        "- **Training pools (`N ∈ {128, 256, 512, 1024, 2048}`):** Nested, stratified subsets of the 2,048 pool (`DATA_SEED=0`), strictly containing the fixed 128 feedback sentences (`pool_128 = feedback_idx ⊂ pool_256 ⊂ pool_512 ⊂ pool_1024 ⊂ pool_2048`).",
        "- **Protocol & Hyperparameters:** `G=1,000`, `batch_size=64`, checkpoints at `[0, 50, 100, 200, 400, 600, 1000]`, exact rung `(lr, wd)`: `logreg (1e-3, 0)`, `mlp (3e-4, 0.01)`, `deepmlp (3e-4, 0.01)`, `attn640 (3e-4, 0)`.",
        "- **Reporting conventions:** Dev (`n=872`) is primary; `main` test (`n=1,821`) is frozen-protocol, and all non-main test evaluations are marked **exploratory (`test*`)**. All spreads are `mean ± sample SD (ddof=1)` across seeds, matching `scripts/analyze.py`. Gap = paired `LLM→Num − Num only`; wins = seeds with `gap > 0`.",
        f"- **`N=2048` verification:** Deterministic AdamW replay matched saved `num_only.npz` (`max_abs_diff < 1e-5`, observed max `{max(n2048_replay_diffs.values()):.2e}`) and matched `results/overnight_digest.md` to 4 decimal places across all 7 configs.",
        "",
        "## 1. Nested Stratified Pool Verification",
        "",
        "| `N` | Positive | Negative | Pos Frac | Contains Feedback (`n=128`) | Strict Superset of Prev |",
        "|---|---|---|---|---|---|",
    ]
    for n in POOL_SIZES:
        pm = pool_meta[n]
        lines.append(
            f"| {n} | {pm['pos']} | {pm['neg']} | {pm['pos_frac']:.4f} | Yes | "
            f"{'Yes' if pm['strict_superset_of_prev'] else '— (base)'} |"
        )
    lines.append("")

    # Compact cross-rung summary at fixed G=1,000 and early-stopped (best dev CE & best dev acc)
    for title, regime, show_steps in [
        ("## 2. Fixed `G = 1,000` Sample-Efficiency Curves", "fixed_1000", False),
        ("## 3. Early-Stopped (Best Dev CE Among `[0, 50, 100, 200, 400, 600, 1000]`)", "best_dev_ce", True),
        ("## 4. Early-Stopped (Best Dev Accuracy Among `[0, 50, 100, 200, 400, 600, 1000]`)", "best_dev_acc", True),
    ]:
        lines.append(title)
        lines.append("")
        for cfg in CONFIGS:
            c = configs_out[cfg["key"]]
            t_col = "Test* (exploratory)" if c["test_is_exploratory"] else "Test (main)"
            t_hdr = "Test*" if c["test_is_exploratory"] else "Test"
            lines.append(f"### {c['label']} — `{c['source_dir']}`, `lr={c['lr']:g}`, `wd={c['wd']:g}`")
            lines.append("")
            if show_steps:
                lines.append(
                    f"| `N` | Step (`Num` / `LLM→Num`) | Dev `Num only` | Dev `LLM→Num` | Dev Gap (`Δ`) | Dev Wins | "
                    f"{t_col} `Num only` | {t_hdr} `LLM→Num` | {t_hdr} Gap (`Δ`) | {t_hdr} Wins |"
                )
                lines.append("|---|---|---|---|---|---|---|---|---|---|")
            else:
                lines.append(
                    f"| `N` | Dev `Num only` | Dev `LLM→Num` | Dev Gap (`Δ`) | Dev Wins | "
                    f"{t_col} `Num only` | {t_hdr} `LLM→Num` | {t_hdr} Gap (`Δ`) | {t_hdr} Wins |"
                )
                lines.append("|---|---|---|---|---|---|---|---|---|")

            for n in POOL_SIZES:
                agg_r = c["per_N"][str(n)]["aggregate"][regime]
                dv = agg_r["dev"]
                tv = agg_r["test"]
                if show_steps:
                    st_str = f"{_fmt_step(agg_r['num_only_step'])} / {_fmt_step(agg_r['llm_then_num_step'])}"
                    lines.append(
                        f"| {n} | {st_str} | {_fmt_ms(dv['num_only_acc'])} | {_fmt_ms(dv['llm_then_num_acc'])} | "
                        f"{_fmt_ms(dv['gap_acc'], signed=True)} | {_fmt_wins(dv['gap_acc'])} | "
                        f"{_fmt_ms(tv['num_only_acc'])} | {_fmt_ms(tv['llm_then_num_acc'])} | "
                        f"{_fmt_ms(tv['gap_acc'], signed=True)} | {_fmt_wins(tv['gap_acc'])} |"
                    )
                else:
                    lines.append(
                        f"| {n} | {_fmt_ms(dv['num_only_acc'])} | {_fmt_ms(dv['llm_then_num_acc'])} | "
                        f"{_fmt_ms(dv['gap_acc'], signed=True)} | {_fmt_wins(dv['gap_acc'])} | "
                        f"{_fmt_ms(tv['num_only_acc'])} | {_fmt_ms(tv['llm_then_num_acc'])} | "
                        f"{_fmt_ms(tv['gap_acc'], signed=True)} | {_fmt_wins(tv['gap_acc'])} |"
                    )
            lines.append("")

    # Compact cross-rung comparison table: Dev & Test(*) Gap across N for Fixed G=1000 vs Best-Dev-CE
    lines.extend([
        "## 5. Cross-Rung Summary: Paired `LLM→Num − Num only` Gap (`mean ± SD`, wins) Across `N`",
        "",
        "| Rung / Config | Regime | `N=128` (dev / test) | `N=256` (dev / test) | `N=512` (dev / test) | `N=1024` (dev / test) | `N=2048` (dev / test) |",
        "|---|---|---|---|---|---|---|",
    ])
    for cfg in CONFIGS:
        c = configs_out[cfg["key"]]
        tag = "" if not c["test_is_exploratory"] else "*"
        for reg_name, reg_key in [("Fixed G=1000", "fixed_1000"), ("Early-stop (dev CE)", "best_dev_ce"), ("Early-stop (dev acc)", "best_dev_acc")]:
            cells = []
            for n in POOL_SIZES:
                r = c["per_N"][str(n)]["aggregate"][reg_key]
                dg = r["dev"]["gap_acc"]
                tg = r["test"]["gap_acc"]
                cells.append(
                    f"{dg['mean']:+.3f}±{dg['sd']:.3f} ({_fmt_wins(dg)}) / "
                    f"{tg['mean']:+.3f}±{tg['sd']:.3f}{tag} ({_fmt_wins(tg)})"
                )
            lines.append(f"| {c['label']} | {reg_name} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(r"*\*Test evaluations on non-main runs are exploratory (`test*`); `main` (`mlp` Claude s0–4) uses the frozen-protocol test split.*")
    lines.append("")

    tables_path = OUT_DIR / "tables.md"
    tables_path.write_text("\n".join(lines))
    print(f"Wrote {tables_path} (total wall: {time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
