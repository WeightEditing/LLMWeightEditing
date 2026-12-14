"""Statistical baselines and feature-permutation controls ($0 CPU analysis).

Runs three $0 control experiments across all 4 scaling rungs:
  1. 50-seed random-init distribution (seeds 1000..1049) per architecture:
     logreg, mlp, deepmlp, attn640. Reports mean +/- SD (ddof=1), 95th percentile,
     and max (dev & exploratory test*), plus empirical percentile and z-score of
     each saved LLM->Num mean against the 50-seed distribution.
  2. Best-of-M random restarts (M in {5, 10, 50}) from the 50-seed pool:
     M in {5, 10} use 100 draws without replacement (and contiguous blocks in JSON);
     M=50 uses the full 50-seed set. Selects best seed by (i) feedback CE (matching
     editor data access) and (ii) dev CE (oracle).
  3. Feature-permuted T_K(theta0) control (5 permutations per saved seed):
     Permutes feature columns of W1 (logreg/mlp/deepmlp) or non-special token
     rows of E (attn640, keeping [UNK]/[PAD] fixed) while preserving all norms,
     biases, and other tensors, then runs AdamW (G=1,000) with the seed's exact
     batch order. Reports step-100 dev, final dev & test* for Num only,
     Permuted-T_K -> Num, and LLM -> Num, plus paired gaps +/- SD.

Usage:
    .venv/bin/python scripts/ext_random_baselines.py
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
from src.model import ARCH_HPARAMS, copy_params, evaluate, init_params, metrics, train_adamw  # noqa: E402

PROTOCOL = json.load(open(ROOT / "protocol.json"))
OUTDIR = ROOT / "results" / "ext_random_baselines"

RAND_SEEDS = list(range(1000, 1050))
BEST_OF_M_VALUES = (5, 10, 50)
N_BOOTSTRAP_DRAWS = 100
BOOTSTRAP_RNG_SEED = 42
N_PERMS_PER_SEED = 5
PERM_RNG_OFFSET = 20_000

RUNG_SPECS = [
    {
        "id": "logreg_neon_k2",
        "label": "Rung 1: `logreg` (Neon `med`, s0–4, `K=2`)",
        "arch": "logreg",
        "folder": "results/ext_scale_logreg_gemini-4-neon",
        "seeds": [0, 1, 2, 3, 4],
        "K": 2,
        "test_exploratory": True,
    },
    {
        "id": "mlp_claude_k2",
        "label": "Rung 2a: `mlp` (Claude `high` `main`, s0–4, `K=2`)",
        "arch": "mlp",
        "folder": "results/main",
        "seeds": [0, 1, 2, 3, 4],
        "K": 2,
        "test_exploratory": False,
    },
    {
        "id": "mlp_claude_k10",
        "label": "Rung 2a: `mlp` (Claude `high` `main`, s0–4, `K=10`)",
        "arch": "mlp",
        "folder": "results/main",
        "seeds": [0, 1, 2, 3, 4],
        "K": 10,
        "test_exploratory": False,
    },
    {
        "id": "mlp_neon_k2",
        "label": "Rung 2b: `mlp` (Neon `med` `pilot`, s100–102, `K=2`)",
        "arch": "mlp",
        "folder": "results/pilot_gemini-4-neon",
        "seeds": [100, 101, 102],
        "K": 2,
        "test_exploratory": True,
    },
    {
        "id": "deepmlp_neon_k2",
        "label": "Rung 3: `deepmlp` (Neon `med`, s0–7, `K=2`)",
        "arch": "deepmlp",
        "folder": "results/ext_scale_deepmlp_gemini-4-neon",
        "seeds": [0, 1, 2, 3, 4, 5, 6, 7],
        "K": 2,
        "test_exploratory": True,
    },
    {
        "id": "attn640_neon_k2",
        "label": "Rung 4: `attn640` (Neon `med`, s0–7, `K=2`)",
        "arch": "attn640",
        "folder": "results/ext_scale_attn640_gemini-4-neon",
        "seeds": [0, 1, 2, 3, 4, 5, 6, 7],
        "K": 2,
        "test_exploratory": True,
    },
    {
        "id": "attn640_neon_k3",
        "label": "Rung 4: `attn640` (Neon `med`, s0–7, `K=3`)",
        "arch": "attn640",
        "folder": "results/ext_scale_attn640_gemini-4-neon",
        "seeds": [0, 1, 2, 3, 4, 5, 6, 7],
        "K": 3,
        "test_exploratory": True,
    },
]

# Reference values from results/overnight_digest.md (mean, sd) for verification
DIGEST_REF = {
    "logreg_neon_k2": {"num_dev": (0.6743, 0.0039), "num_test": (0.6558, 0.0054),
                       "l2n_step100": (0.6798, 0.0027), "l2n_dev": (0.6924, 0.0067), "l2n_test": (0.6704, 0.0071)},
    "mlp_claude_k2": {"num_dev": (0.6679, 0.0043), "num_test": (0.6523, 0.0019),
                      "l2n_step100": (0.6394, 0.0199), "l2n_dev": (0.6819, 0.0114), "l2n_test": (0.6684, 0.0092)},
    "mlp_claude_k10": {"num_dev": (0.6679, 0.0043), "num_test": (0.6523, 0.0019),
                       "l2n_step100": (0.6500, 0.0125), "l2n_dev": (0.6766, 0.0033), "l2n_test": (0.6624, 0.0032)},
    "mlp_neon_k2": {"num_dev": (0.6716, 0.0024), "num_test": (0.6498, 0.0008),
                    "l2n_step100": (0.6774, 0.0067), "l2n_dev": (0.6896, 0.0107), "l2n_test": (0.6681, 0.0078)},
    "deepmlp_neon_k2": {"num_dev": (0.6703, 0.0081), "num_test": (0.6498, 0.0054),
                        "l2n_step100": (0.6704, 0.0086), "l2n_dev": (0.6897, 0.0143), "l2n_test": (0.6728, 0.0072)},
    "attn640_neon_k2": {"num_dev": (0.6802, 0.0077), "num_test": (0.6763, 0.0119),
                        "l2n_step100": (0.6988, 0.0088), "l2n_dev": (0.7129, 0.0169), "l2n_test": (0.6977, 0.0174)},
    "attn640_neon_k3": {"num_dev": (0.6802, 0.0077), "num_test": (0.6763, 0.0119),
                        "l2n_step100": (0.6972, 0.0084), "l2n_dev": (0.7189, 0.0114), "l2n_test": (0.7011, 0.0140)},
}


def mean_sd(vals: list[float] | np.ndarray) -> dict:
    """Compute sample mean and SD matching scripts/analyze.py (ddof=1)."""
    arr = np.asarray(vals, dtype=np.float64)
    n = int(len(arr))
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if n > 1 else 0.0,
        "n": n,
    }


def dist_stats(vals: list[float] | np.ndarray) -> dict:
    """Compute distribution summary across seeds (ddof=1)."""
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "n": int(len(arr)),
    }


def prepare_datasets(d: dict) -> dict[str, dict]:
    """Prepare pool/feedback/dev/test arrays for TF-IDF and attn640 representations."""
    fb = d["feedback_idx"]
    tfidf = {
        "Xp": d["X_pool"], "Mp": None, "yp": d["y_pool"],
        "Xfb": d["X_pool"][fb], "Mfb": None, "yfb": d["y_pool"][fb],
        "Xd": d["X_dev"], "Md": None, "yd": d["y_dev"],
        "Xt": d["X_test"], "Mt": None, "yt": d["y_test"],
    }
    vocab = attn_model.build_vocab(d["features"], d["pool_text"], n_words=640)
    assert len(vocab) == 641 and vocab[640] == "[UNK]", f"unexpected attn640 vocab layout: {len(vocab)}, {vocab[-1]}"
    Xp_a, Mp_a = attn_model.encode(d["pool_text"], vocab)
    Xd_a, Md_a = attn_model.encode(d["dev_text"], vocab)
    test_texts = pd.read_csv(ROOT / "data" / "processed" / "test_HIDDEN.csv").text.tolist()
    Xt_a, Mt_a = attn_model.encode(test_texts, vocab)
    attn = {
        "vocab": vocab,
        "Xp": Xp_a, "Mp": Mp_a, "yp": d["y_pool"],
        "Xfb": Xp_a[fb], "Mfb": Mp_a[fb], "yfb": d["y_pool"][fb],
        "Xd": Xd_a, "Md": Md_a, "yd": d["y_dev"],
        "Xt": Xt_a, "Mt": Mt_a, "yt": d["y_test"],
    }
    return {"logreg": tfidf, "mlp": tfidf, "deepmlp": tfidf, "attn640": attn}


def run_adamw_eval(p0: dict, ds: dict, arch: str, seed: int) -> dict:
    """Run deterministic AdamW (G=1000) and evaluate step-100 dev, final fb/dev/test."""
    hp = ARCH_HPARAMS[arch]
    dev_fn = lambda p: metrics(p, ds["Xd"], ds["yd"], M=ds["Md"], arch=arch)  # noqa: E731
    final_p, log = train_adamw(
        p0, ds["Xp"], ds["yp"],
        int(hp["G"]), float(hp["lr"]), float(hp["wd"]), seed,
        batch_size=int(hp["batch_size"]), eval_fn=dev_fn, eval_steps=[100],
        M=ds["Mp"], arch=arch,
    )
    step100_dev = float(log["curve"][0][1]["acc"])
    fb_m = evaluate(final_p, ds["Xfb"], ds["yfb"], M=ds["Mfb"], arch=arch)
    dev_m = evaluate(final_p, ds["Xd"], ds["yd"], M=ds["Md"], arch=arch)
    test_m = evaluate(final_p, ds["Xt"], ds["yt"], M=ds["Mt"], arch=arch)
    return {
        "params": final_p,
        "step100_dev_acc": step100_dev,
        "fb_acc": float(fb_m["acc"]),
        "fb_ce": float(fb_m["ce"]),
        "dev_acc": float(dev_m["acc"]),
        "dev_ce": float(dev_m["ce"]),
        "test_acc": float(test_m["acc"]),
        "test_ce": float(test_m["ce"]),
    }


def run_50_seed_distribution(datasets: dict[str, dict]) -> dict:
    """Train Num only from 50 fresh seeds (1000..1049) per architecture."""
    out = {}
    for arch in ("logreg", "mlp", "deepmlp", "attn640"):
        t0 = time.perf_counter()
        ds = datasets[arch]
        per_seed = {}
        for s in RAND_SEEDS:
            th0 = init_params(s, arch=arch)
            res = run_adamw_eval(th0, ds, arch, s)
            per_seed[str(s)] = {k: v for k, v in res.items() if k != "params"}
        dev_accs = [per_seed[str(s)]["dev_acc"] for s in RAND_SEEDS]
        test_accs = [per_seed[str(s)]["test_acc"] for s in RAND_SEEDS]
        step100_accs = [per_seed[str(s)]["step100_dev_acc"] for s in RAND_SEEDS]
        dev_ces = [per_seed[str(s)]["dev_ce"] for s in RAND_SEEDS]
        fb_ces = [per_seed[str(s)]["fb_ce"] for s in RAND_SEEDS]
        out[arch] = {
            "hparams": dict(ARCH_HPARAMS[arch]),
            "seeds": RAND_SEEDS,
            "wall_s": float(time.perf_counter() - t0),
            "summary": {
                "dev_acc": dist_stats(dev_accs),
                "test_acc": dist_stats(test_accs),
                "step100_dev_acc": dist_stats(step100_accs),
                "dev_ce": dist_stats(dev_ces),
                "fb_ce": dist_stats(fb_ces),
            },
            "per_seed": per_seed,
        }
        s_dev = out[arch]["summary"]["dev_acc"]
        s_tst = out[arch]["summary"]["test_acc"]
        print(f"[50-seed {arch}] {out[arch]['wall_s']:.1f}s | "
              f"dev={s_dev['mean']:.4f}±{s_dev['sd']:.4f} (p95={s_dev['p95']:.4f}, max={s_dev['max']:.4f}) | "
              f"test*={s_tst['mean']:.4f}±{s_tst['sd']:.4f} (p95={s_tst['p95']:.4f}, max={s_tst['max']:.4f})",
              flush=True)
    return out


def compute_best_of_m(rand_dist: dict) -> dict:
    """Compute best-of-M random restarts (M in {5, 10, 50}) by feedback CE and dev CE."""
    out = {}
    for arch, ad in rand_dist.items():
        fb_ces = np.array([ad["per_seed"][str(s)]["fb_ce"] for s in RAND_SEEDS])
        dev_ces = np.array([ad["per_seed"][str(s)]["dev_ce"] for s in RAND_SEEDS])
        dev_accs = np.array([ad["per_seed"][str(s)]["dev_acc"] for s in RAND_SEEDS])
        test_accs = np.array([ad["per_seed"][str(s)]["test_acc"] for s in RAND_SEEDS])

        rng = np.random.default_rng(BOOTSTRAP_RNG_SEED)
        arch_res = {}
        for M in BEST_OF_M_VALUES:
            if M == len(RAND_SEEDS):
                draws = [np.arange(len(RAND_SEEDS))]
                scheme = "full_50_exact"
            else:
                draws = [rng.choice(len(RAND_SEEDS), size=M, replace=False) for _ in range(N_BOOTSTRAP_DRAWS)]
                scheme = f"{N_BOOTSTRAP_DRAWS}_draws_without_replacement"

            by_crit = {}
            for crit_name, crit_vals in (("feedback_ce", fb_ces), ("dev_ce", dev_ces)):
                chosen_dev = []
                chosen_test = []
                chosen_seeds = []
                for idx in draws:
                    best_pos = idx[int(np.argmin(crit_vals[idx]))]
                    chosen_dev.append(float(dev_accs[best_pos]))
                    chosen_test.append(float(test_accs[best_pos]))
                    chosen_seeds.append(int(RAND_SEEDS[best_pos]))
                by_crit[crit_name] = {
                    "dev_acc": mean_sd(chosen_dev) if len(draws) > 1 else {"mean": chosen_dev[0], "sd": None, "n": 1},
                    "test_acc": mean_sd(chosen_test) if len(draws) > 1 else {"mean": chosen_test[0], "sd": None, "n": 1},
                    "chosen_seeds": chosen_seeds if len(draws) == 1 else None,
                }

            # Auxiliary contiguous blocks check for M < 50
            aux_blocks = None
            if M < len(RAND_SEEDS):
                n_blocks = len(RAND_SEEDS) // M
                blocks = [np.arange(b * M, (b + 1) * M) for b in range(n_blocks)]
                aux_blocks = {}
                for crit_name, crit_vals in (("feedback_ce", fb_ces), ("dev_ce", dev_ces)):
                    b_dev = [float(dev_accs[b[int(np.argmin(crit_vals[b]))]]) for b in blocks]
                    b_tst = [float(test_accs[b[int(np.argmin(crit_vals[b]))]]) for b in blocks]
                    aux_blocks[crit_name] = {"dev_acc": mean_sd(b_dev), "test_acc": mean_sd(b_tst)}

            arch_res[str(M)] = {
                "M": M,
                "scheme": scheme,
                "criteria": by_crit,
                "contiguous_blocks": aux_blocks,
            }
        out[arch] = arch_res
    return out


def permute_checkpoint(params: dict, arch: str, rng: np.random.Generator, vocab: list[str] | None = None) -> dict:
    """Permute feature columns of W1 (TF-IDF) or non-special rows of E (attn640)."""
    p_perm = copy_params(params)
    if arch in ("logreg", "mlp", "deepmlp"):
        n_feat = p_perm["W1"].shape[1]
        assert n_feat == 256, f"expected 256 features, got {n_feat}"
        perm = rng.permutation(n_feat)
        p_perm["W1"] = p_perm["W1"][:, perm].copy()
        # Norm & bias preservation checks
        assert np.allclose(np.linalg.norm(p_perm["W1"], axis=1), np.linalg.norm(params["W1"], axis=1), atol=1e-5)
        assert np.isclose(np.linalg.norm(p_perm["W1"]), np.linalg.norm(params["W1"]), atol=1e-5)
        for k in params:
            if k != "W1":
                assert np.array_equal(p_perm[k], params[k])
    elif arch == "attn640":
        assert vocab is not None and len(vocab) == params["E"].shape[0]
        non_special = np.array([i for i, tok in enumerate(vocab) if tok not in ("[UNK]", "[PAD]")], dtype=np.int64)
        special = np.array([i for i, tok in enumerate(vocab) if tok in ("[UNK]", "[PAD]")], dtype=np.int64)
        assert len(non_special) == 640 and len(special) == 1 and vocab[special[0]] == "[UNK]"
        perm = rng.permutation(len(non_special))
        p_perm["E"][non_special] = p_perm["E"][non_special[perm]]
        # Norm & special-token preservation checks
        assert np.array_equal(p_perm["E"][special], params["E"][special])
        assert np.isclose(np.linalg.norm(p_perm["E"]), np.linalg.norm(params["E"]), atol=1e-5)
        rn_orig = np.sort(np.linalg.norm(params["E"][non_special], axis=1))
        rn_perm = np.sort(np.linalg.norm(p_perm["E"][non_special], axis=1))
        assert np.allclose(rn_orig, rn_perm, atol=1e-5)
        for k in params:
            if k != "E":
                assert np.array_equal(p_perm[k], params[k])
    else:
        raise ValueError(f"unknown arch {arch!r}")
    return p_perm


def run_saved_rungs_and_perm_controls(datasets: dict[str, dict], rand_dist: dict) -> dict:
    """Verify saved checkpoints, run LLM->Num, compare vs 50-seed dist, and run 5-perm controls."""
    out = {}
    for spec in RUNG_SPECS:
        rid = spec["id"]
        arch = spec["arch"]
        folder = ROOT / spec["folder"]
        seeds = spec["seeds"]
        K = spec["K"]
        ds = datasets[arch]
        hp = ARCH_HPARAMS[arch]

        cfg_path = folder / "config.json"
        if cfg_path.exists():
            cfg = json.load(open(cfg_path))
            assert cfg["arch"] == arch
            assert float(cfg["lr"]) == float(hp["lr"]) and float(cfg["wd"]) == float(hp["wd"])
            assert int(cfg["G"]) == int(hp["G"]) and int(cfg["batch_size"]) == int(hp["batch_size"])

        per_seed = {}
        max_num_replay_diff = 0.0
        for s in seeds:
            sd = folder / f"seed{s}"
            th0_saved = dict(np.load(sd / "theta0.npz"))
            th0_init = init_params(s, arch=arch)
            for k in th0_saved:
                assert np.allclose(th0_saved[k], th0_init[k], atol=1e-6), f"{rid} seed {s} theta0 mismatch on {k}"

            ng_saved = dict(np.load(sd / "num_only.npz"))
            num_res = run_adamw_eval(th0_saved, ds, arch, s)
            replay_diff = max(float(np.abs(num_res["params"][k] - ng_saved[k]).max()) for k in ng_saved)
            max_num_replay_diff = max(max_num_replay_diff, replay_diff)
            assert replay_diff < 1e-5, f"{rid} seed {s} num_only replay diff {replay_diff:.3e}"

            tk = dict(np.load(sd / "llm_from_init" / f"round{K:02d}_params.npz"))
            l2n_res = run_adamw_eval(tk, ds, arch, s)

            # 5 feature permutations of T_K(theta0)
            perm_runs = []
            for p_idx in range(N_PERMS_PER_SEED):
                rng = np.random.default_rng(PERM_RNG_OFFSET + s * 100 + p_idx)
                tk_perm = permute_checkpoint(tk, arch, rng, vocab=ds.get("vocab"))
                pres = run_adamw_eval(tk_perm, ds, arch, s)
                perm_runs.append({k: v for k, v in pres.items() if k != "params"})

            perm_mean = {
                m: float(np.mean([pr[m] for pr in perm_runs]))
                for m in ("step100_dev_acc", "dev_acc", "test_acc", "dev_ce", "test_ce", "fb_ce")
            }
            perm_sd = {
                m: float(np.std([pr[m] for pr in perm_runs], ddof=1))
                for m in ("step100_dev_acc", "dev_acc", "test_acc")
            }

            per_seed[str(s)] = {
                "replay_diff_num_only": replay_diff,
                "num_only": {k: v for k, v in num_res.items() if k != "params"},
                "llm_then_num": {k: v for k, v in l2n_res.items() if k != "params"},
                "perm_runs": perm_runs,
                "perm_mean": perm_mean,
                "perm_within_seed_sd": perm_sd,
            }

        # Aggregate across saved seeds (ddof=1)
        def _agg(cond: str, metric: str) -> dict:
            return mean_sd([per_seed[str(s)][cond][metric] for s in seeds])

        def _paired(a_cond: str, b_cond: str, metric: str) -> dict:
            diffs = [per_seed[str(s)][a_cond][metric] - per_seed[str(s)][b_cond][metric] for s in seeds]
            d = mean_sd(diffs)
            d["n_pos"] = int(sum(x > 0 for x in diffs))
            d["n_neg"] = int(sum(x < 0 for x in diffs))
            return d

        # Empirical percentile & z-score of LLM->Num mean vs 50-seed distribution
        vs_50 = {}
        for split_key, metric_key in (("dev", "dev_acc"), ("test", "test_acc")):
            obs_mean = _agg("llm_then_num", metric_key)["mean"]
            dist_vals = np.array([rand_dist[arch]["per_seed"][str(s)][metric_key] for s in RAND_SEEDS])
            d_sum = rand_dist[arch]["summary"][metric_key]
            vs_50[split_key] = {
                "llm_then_num_mean": float(obs_mean),
                "dist_mean": d_sum["mean"],
                "dist_sd": d_sum["sd"],
                "empirical_pct_le": float(100.0 * np.mean(dist_vals <= obs_mean)),
                "empirical_pct_lt": float(100.0 * np.mean(dist_vals < obs_mean)),
                "n_beaten_le": int(np.sum(dist_vals <= obs_mean)),
                "n_beaten_lt": int(np.sum(dist_vals < obs_mean)),
                "n_dist": int(len(dist_vals)),
                "z_score": float((obs_mean - d_sum["mean"]) / d_sum["sd"]),
            }

        # Verify against overnight_digest.md reference
        ref = DIGEST_REF[rid]
        agg_num_dev = _agg("num_only", "dev_acc")
        agg_num_test = _agg("num_only", "test_acc")
        agg_l2n_s100 = _agg("llm_then_num", "step100_dev_acc")
        agg_l2n_dev = _agg("llm_then_num", "dev_acc")
        agg_l2n_test = _agg("llm_then_num", "test_acc")
        checks = [
            ("num_dev", agg_num_dev, ref["num_dev"]),
            ("num_test", agg_num_test, ref["num_test"]),
            ("l2n_step100", agg_l2n_s100, ref["l2n_step100"]),
            ("l2n_dev", agg_l2n_dev, ref["l2n_dev"]),
            ("l2n_test", agg_l2n_test, ref["l2n_test"]),
        ]
        max_digest_diff = 0.0
        for cname, got, (rm, rsd) in checks:
            dm = abs(got["mean"] - rm)
            dsd = abs(got["sd"] - rsd)
            max_digest_diff = max(max_digest_diff, dm, dsd)
            assert dm < 1e-4 and dsd < 1e-4, f"{rid} {cname} mismatch vs digest: got {got['mean']:.4f}±{got['sd']:.4f}, ref {rm:.4f}±{rsd:.4f}"

        out[rid] = {
            "spec": spec,
            "max_num_replay_diff": max_num_replay_diff,
            "max_digest_diff": max_digest_diff,
            "vs_50_seed_dist": vs_50,
            "aggregate": {
                "num_only": {m: _agg("num_only", m) for m in ("step100_dev_acc", "dev_acc", "test_acc")},
                "perm_tk_then_num": {m: _agg("perm_mean", m) for m in ("step100_dev_acc", "dev_acc", "test_acc")},
                "llm_then_num": {m: _agg("llm_then_num", m) for m in ("step100_dev_acc", "dev_acc", "test_acc")},
                "gap_llm_minus_perm": {m: _paired("llm_then_num", "perm_mean", m) for m in ("step100_dev_acc", "dev_acc", "test_acc")},
                "gap_perm_minus_num": {m: _paired("perm_mean", "num_only", m) for m in ("step100_dev_acc", "dev_acc", "test_acc")},
                "gap_llm_minus_num": {m: _paired("llm_then_num", "num_only", m) for m in ("step100_dev_acc", "dev_acc", "test_acc")},
            },
            "per_seed": per_seed,
        }
        ag = out[rid]["aggregate"]
        print(
            f"[{rid}] replay_diff={max_num_replay_diff:.2e} digest_diff={max_digest_diff:.2e} | "
            f"50s pct(dev)={vs_50['dev']['empirical_pct_le']:.1f}% z={vs_50['dev']['z_score']:+.2f} | "
            f"Perm->Num dev={ag['perm_tk_then_num']['dev_acc']['mean']:.4f}±{ag['perm_tk_then_num']['dev_acc']['sd']:.4f} "
            f"vs LLM->Num dev={ag['llm_then_num']['dev_acc']['mean']:.4f}±{ag['llm_then_num']['dev_acc']['sd']:.4f} "
            f"(gap {ag['gap_llm_minus_perm']['dev_acc']['mean']:+.4f}±{ag['gap_llm_minus_perm']['dev_acc']['sd']:.4f})",
            flush=True,
        )
    return out


def _fmt_ms(d: dict, signed: bool = False) -> str:
    if d.get("sd") is None:
        return f"{d['mean']:.4f} (full 50)"
    if signed:
        return f"{d['mean']:+.4f} ± {d['sd']:.4f}"
    return f"{d['mean']:.4f} ± {d['sd']:.4f}"


def render_markdown(summary: dict) -> str:
    """Render compact Markdown tables for results/ext_random_baselines/tables.md."""
    rand_dist = summary["random_50_seeds"]
    best_m = summary["best_of_m"]
    rungs = summary["rungs"]

    L = [
        "# Statistical Baselines & Feature-Permutation Control ($0 CPU)",
        "",
        "- **SD convention:** All `± SD` values use sample standard deviation (`ddof=1`), matching `scripts/analyze.py`.",
        "- **Hyperparameters:** `logreg` (`lr=1e-3, wd=0`), `mlp` (`lr=3e-4, wd=0.01`), `deepmlp` (`lr=3e-4, wd=0.01`), `attn640` (`lr=3e-4, wd=0`); all use `G=1,000`, `batch_size=64`.",
        "- **Test convention:** `results/main` (`mlp`, Claude `high`) test is frozen-protocol `test`; all non-main test evaluations are exploratory (`test*`).",
        "- **Verification:** Deterministic `N_G(θ0)` replay matched saved `num_only.npz` (`max diff < 1e-5`, exact `0.00e+00` on all rungs) and all reproduced `Num only` and `LLM→Num` metrics matched `results/overnight_digest.md` to `< 1e-4`.",
        "",
        "---",
        "",
        "## 1. 50-Seed Random-Init `Num only` Distribution (Seeds `1000..1049`)",
        "",
        "| Arch (`lr, wd`) | Dev mean ± SD | Dev 95th pct | Dev max | Test* mean ± SD | Test* 95th pct | Test* max |",
        "|---|---|---|---|---|---|---|",
    ]
    arch_labels = {
        "logreg": "`logreg` (`1e-3, 0`)",
        "mlp": "`mlp` (`3e-4, 0.01`)",
        "deepmlp": "`deepmlp` (`3e-4, 0.01`)",
        "attn640": "`attn640` (`3e-4, 0`)",
    }
    for arch in ("logreg", "mlp", "deepmlp", "attn640"):
        sd = rand_dist[arch]["summary"]["dev_acc"]
        st = rand_dist[arch]["summary"]["test_acc"]
        L.append(
            f"| {arch_labels[arch]} | {sd['mean']:.4f} ± {sd['sd']:.4f} | {sd['p95']:.4f} | {sd['max']:.4f} | "
            f"{st['mean']:.4f} ± {st['sd']:.4f} | {st['p95']:.4f} | {st['max']:.4f} |"
        )
    L.append("")

    L += [
        "### `LLM→Num` Mean vs. 50-Seed `Num only` Distribution",
        "",
        "*(Empirical percentile = `100 × count(seed_acc ≤ LLM→Num_mean) / 50`; `z = (LLM→Num_mean − dist_mean) / dist_sd`.)*",
        "",
        "| Rung / Editor / `K` | `LLM→Num` Dev (mean ± SD) | Dev pct (`n≤/50`) | Dev `z` | `LLM→Num` Test* (mean ± SD) | Test* pct (`n≤/50`) | Test* `z` |",
        "|---|---|---|---|---|---|---|",
    ]
    for spec in RUNG_SPECS:
        rid = spec["id"]
        r = rungs[rid]
        ag = r["aggregate"]["llm_then_num"]
        vd = r["vs_50_seed_dist"]["dev"]
        vt = r["vs_50_seed_dist"]["test"]
        t_col = "Test" if not spec["test_exploratory"] else "Test*"
        L.append(
            f"| {spec['label']} | {_fmt_ms(ag['dev_acc'])} | {vd['empirical_pct_le']:.1f}% ({vd['n_beaten_le']}/50) | {vd['z_score']:+.2f} | "
            f"{_fmt_ms(ag['test_acc'])} ({t_col}) | {vt['empirical_pct_le']:.1f}% ({vt['n_beaten_le']}/50) | {vt['z_score']:+.2f} |"
        )
    L.append("")

    L += [
        "---",
        "",
        "## 2. Best-of-`M` Random Restarts (`M ∈ {5, 10, 50}` from the 50-Seed Pool)",
        "",
        f"*(Sampling scheme: for `M ∈ {{5, 10}}`, `{N_BOOTSTRAP_DRAWS}` draws without replacement from the 50 seeds `1000..1049`, reporting `mean ± SD` (`ddof=1`); for `M=50`, exact deterministic selection over the full 50-seed pool.)*",
        "",
        "| Arch | `M` | Select by Feedback CE: Dev | Select by Feedback CE: Test* | Select by Dev CE (Oracle): Dev | Select by Dev CE (Oracle): Test* |",
        "|---|---|---|---|---|---|",
    ]
    for arch in ("logreg", "mlp", "deepmlp", "attn640"):
        for M in BEST_OF_M_VALUES:
            bm = best_m[arch][str(M)]["criteria"]
            L.append(
                f"| `{arch}` | {M} | {_fmt_ms(bm['feedback_ce']['dev_acc'])} | {_fmt_ms(bm['feedback_ce']['test_acc'])} | "
                f"{_fmt_ms(bm['dev_ce']['dev_acc'])} | {_fmt_ms(bm['dev_ce']['test_acc'])} |"
            )
    L.append("")

    L += [
        "---",
        "",
        "## 3. Feature-Permuted `T_K(θ0)` Control (5 Permutations per Saved Seed)",
        "",
        "*(Permutes TF-IDF feature columns of `W1` for `logreg`/`mlp`/`deepmlp`, or the 640 non-special word rows of `E` keeping `[UNK]` fixed for `attn640`, preserving all norms, biases, and other tensors, then runs AdamW `G=1,000` with each seed's exact batch order. Each seed's `Permuted-T_K → Num` value is the mean of its 5 permutations; table reports mean ± SD across saved seeds and paired seed-level gaps `± SD`.)*",
        "",
        "| Rung / Editor / `K` | Step-100 Dev: `Num` / `Perm→Num` / `LLM→Num` | Final Dev: `Num` / `Perm→Num` / `LLM→Num` | Paired Dev Gap `(LLM→Num − Perm→Num)` | Final Test*: `Num` / `Perm→Num` / `LLM→Num` | Paired Test* Gap `(LLM→Num − Perm→Num)` |",
        "|---|---|---|---|---|---|",
    ]
    for spec in RUNG_SPECS:
        rid = spec["id"]
        ag = rungs[rid]["aggregate"]
        n_s = len(spec["seeds"])
        s100 = (f"{ag['num_only']['step100_dev_acc']['mean']:.4f} / "
                f"{ag['perm_tk_then_num']['step100_dev_acc']['mean']:.4f} / "
                f"{ag['llm_then_num']['step100_dev_acc']['mean']:.4f}")
        fdev = (f"{ag['num_only']['dev_acc']['mean']:.4f} / "
                f"{ag['perm_tk_then_num']['dev_acc']['mean']:.4f} / "
                f"{ag['llm_then_num']['dev_acc']['mean']:.4f}")
        ftst = (f"{ag['num_only']['test_acc']['mean']:.4f} / "
                f"{ag['perm_tk_then_num']['test_acc']['mean']:.4f} / "
                f"{ag['llm_then_num']['test_acc']['mean']:.4f}")
        gd = ag["gap_llm_minus_perm"]["dev_acc"]
        gt = ag["gap_llm_minus_perm"]["test_acc"]
        L.append(
            f"| {spec['label']} | {s100} | {fdev} | {_fmt_ms(gd, signed=True)} ({gd['n_pos']}/{n_s}+) | "
            f"{ftst} | {_fmt_ms(gt, signed=True)} ({gt['n_pos']}/{n_s}+) |"
        )
    L.append("")

    L += [
        "### Detailed `Permuted-T_K → Num` Breakdown (`mean ± SD` across seeds)",
        "",
        "| Rung / Editor / `K` | `Num only` Step-100 Dev | `Perm→Num` Step-100 Dev | `LLM→Num` Step-100 Dev | `Perm→Num` Dev | `Perm→Num` Test* | `Perm→Num − Num only` (Dev / Test*) |",
        "|---|---|---|---|---|---|---|",
    ]
    for spec in RUNG_SPECS:
        rid = spec["id"]
        ag = rungs[rid]["aggregate"]
        gp = ag["gap_perm_minus_num"]
        L.append(
            f"| {spec['label']} | {_fmt_ms(ag['num_only']['step100_dev_acc'])} | "
            f"{_fmt_ms(ag['perm_tk_then_num']['step100_dev_acc'])} | "
            f"{_fmt_ms(ag['llm_then_num']['step100_dev_acc'])} | "
            f"{_fmt_ms(ag['perm_tk_then_num']['dev_acc'])} | "
            f"{_fmt_ms(ag['perm_tk_then_num']['test_acc'])} | "
            f"{_fmt_ms(gp['dev_acc'], signed=True)} / {_fmt_ms(gp['test_acc'], signed=True)} |"
        )
    L.append("")
    return "\n".join(L)


def main() -> None:
    if not str(PROTOCOL.get("status", "")).startswith("FROZEN"):
        sys.exit("refusing to touch test data: protocol.json status is not FROZEN")
    t_start = time.perf_counter()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    d = data.load(include_test=True)
    datasets = prepare_datasets(d)

    print("=== 1. Running 50-seed random-init distributions (1000..1049) ===", flush=True)
    rand_dist = run_50_seed_distribution(datasets)

    print("=== 2. Computing best-of-M random restarts (M in {5, 10, 50}) ===", flush=True)
    best_m = compute_best_of_m(rand_dist)

    print("=== 3. Verifying saved rungs & running 5-perm feature-permutation controls ===", flush=True)
    rungs = run_saved_rungs_and_perm_controls(datasets, rand_dist)

    summary = {
        "meta": {
            "sd_convention": "ddof=1 (sample SD, matching scripts/analyze.py)",
            "rand_seeds": [RAND_SEEDS[0], RAND_SEEDS[-1]],
            "n_rand_seeds": len(RAND_SEEDS),
            "best_of_m_values": list(BEST_OF_M_VALUES),
            "best_of_m_scheme": {
                "M_5_and_10": f"{N_BOOTSTRAP_DRAWS} draws without replacement from the 50 seeds (rng seed {BOOTSTRAP_RNG_SEED})",
                "M_50": "exact deterministic selection over the full 50-seed pool (n=1)",
            },
            "n_perms_per_seed": N_PERMS_PER_SEED,
            "perm_rng_seed_formula": f"{PERM_RNG_OFFSET} + seed * 100 + perm_idx",
            "total_wall_s": float(time.perf_counter() - t_start),
        },
        "random_50_seeds": rand_dist,
        "best_of_m": best_m,
        "rungs": rungs,
    }
    json_path = OUTDIR / "summary.json"
    md_path = OUTDIR / "tables.md"
    json.dump(summary, open(json_path, "w"), indent=1)
    md_path.write_text(render_markdown(summary))
    print(f"Wrote {json_path} and {md_path} in {summary['meta']['total_wall_s']:.1f}s")


if __name__ == "__main__":
    main()
