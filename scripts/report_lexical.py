"""Shuffle feature identities after K=2, scoring dev before any numerical training.

Use all seven no-tool cohorts. Shuffle the same 256 W1 columns across rows in
R1–R3, or 640 embedding rows in R4 with [UNK] fixed. Each model seed receives
50 permutations shared across compatible checkpoints. Average permutations
within seed first. Drop is original minus shuffled accuracy in percentage points.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.ext_random_baselines import PERM_RNG_OFFSET, permute_checkpoint  # noqa: E402
from scripts.report_diagnostics import COHORTS, RESULTS, load  # noqa: E402
from src import attn_model, data  # noqa: E402
from src.model import logits  # noqa: E402

OUT = RESULTS / "report_lexical"
N_PERM = 50


def linear_polarity(d):
    """Compare logit contrasts to class-conditional document frequencies outside feedback."""
    active = d["X_pool"] > 0
    fb = np.zeros(len(active), dtype=bool)
    fb[d["feedback_idx"]] = True
    unseen = ~active[fb].any(axis=0)
    frame = pd.DataFrame({"term": d["features"], "n_feedback": active[fb].sum(axis=0)})
    rates = []
    for label in (0, 1):
        sub = active[(d["y_pool"] == label) & ~fb]
        frame[f"n_label_{label}"] = sub.sum(axis=0)
        rates.append((sub.sum(axis=0) + 1) / (len(sub) + 2))
    # Keep algebraically tied ratios tied when assigning average ranks.
    frame["log_ratio"] = np.log(rates[1] / rates[0]).round(12)
    rows = []
    for seed in range(5):
        base = RESULTS / COHORTS["R1 Gemini"] / f"seed{seed}"
        for k in range(3):
            w = load(base / f"llm_from_init/round{k:02d}_params.npz")["W1"]
            margin = w[1] - w[0]
            frame[f"seed{seed}_round{k}"] = margin
            for status, keep in [("absent", unseen), ("present", ~unseen)]:
                rho = spearmanr(margin[keep], frame.log_ratio[keep]).statistic
                rows.append(dict(seed=seed, k=k, feedback=status, features=int(keep.sum()), rho=rho))
    frame.to_csv(OUT / "linear_features.csv", index=False)
    correlations = pd.DataFrame(rows)
    correlations.to_csv(OUT / "linear_correlations.csv", index=False)
    print(correlations.groupby(["feedback", "k"]).rho.agg(["mean", "std"]))


def main():
    d = data.load()
    vocab = attn_model.build_vocab(d["features"], d["pool_text"], n_words=640)
    X_attn, M_attn = attn_model.encode(d["dev_text"], vocab)
    refs = {r["name"]: r for r in json.loads((RESULTS / "ext_trajectories/summary.json").read_text())["runs"]}
    rows = []
    for cohort, folder in COHORTS.items():
        source = RESULTS / folder
        ref = json.loads((source / "summary_with_test.json").read_text()) if folder.endswith("_n8") else refs[folder]
        arch = ref["arch"]
        X, M = (X_attn, M_attn) if arch == "attn640" else (d["X_dev"], None)

        def accuracy(p):
            return float((logits(p, X, M, arch).argmax(1) == d["y_dev"]).mean())

        for seed in ref["seeds"]:
            ckpt = load(source / f"seed{seed}/llm_from_init/round02_params.npz")
            acc = accuracy(ckpt)
            archived = ref["per_seed"][str(seed)]["iso_rounds"]["2"]["llm_only"]["dev"]["acc"]
            np.testing.assert_allclose(acc, archived, rtol=0, atol=1e-12, err_msg=f"{cohort} seed {seed}")
            for i in range(N_PERM):
                rng_seed = PERM_RNG_OFFSET + seed * 100 + i
                perm = permute_checkpoint(ckpt, arch, np.random.default_rng(rng_seed), vocab)
                rows.append(dict(cohort=cohort, seed=seed, perm_index=i, rng_seed=rng_seed,
                                 dev_acc=acc, shuffled_dev_acc=accuracy(perm)))

    draws = pd.DataFrame(rows)
    seeds = draws.groupby(["cohort", "seed"], sort=False, as_index=False).agg(
        n_perm=("perm_index", "nunique"), dev_acc=("dev_acc", "first"),
        shuffled_dev_acc=("shuffled_dev_acc", "mean"))
    seeds["drop_pp"] = 100 * (seeds.dev_acc - seeds.shuffled_dev_acc)
    summary = seeds.groupby("cohort", sort=False, as_index=False).agg(
        n_seeds=("seed", "nunique"), n_perm_per_seed=("n_perm", "min"),
        dev_acc_mean=("dev_acc", "mean"), dev_acc_sd=("dev_acc", "std"),
        shuffled_dev_acc_mean=("shuffled_dev_acc", "mean"), shuffled_dev_acc_sd=("shuffled_dev_acc", "std"),
        drop_pp_mean=("drop_pp", "mean"), drop_pp_sd=("drop_pp", "std"))
    OUT.mkdir(parents=True, exist_ok=True)
    linear_polarity(d)
    for name, frame in [("permutations", draws), ("seeds", seeds), ("summary", summary)]:
        frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
