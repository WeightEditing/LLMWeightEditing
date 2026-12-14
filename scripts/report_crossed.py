"""Sentence and paired-seed inference from archived classifiers. CPU only.

Run after scripts/report_analysis.py. Accuracy effects are *proportions*.
For each endpoint, sample model seeds and sentences independently with replacement,
then take the mean over their Cartesian product. Pair resamples across methods
and across editors that share the same initialization. This quantifies sensitivity
to seeds and sentences conditional on the training pool, tasks and recorded editor
trajectories. It is not a test of a null hypothesis. Intervals are pointwise.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.report_analysis import (  # noqa: E402
    RESULTS, COHORTS, DIFFS, ARCH_HPARAMS, N_EXAMPLES, check_pair,
    data, prepare_datasets, read, weights,
)
from src.model import logits, train_adamw  # noqa: E402

OUT = RESULTS / "report_inference"
PRED = OUT / "crossed_predictions.npz"
PANEL = [(c, 2) for c in COHORTS] + [("r2_claude", 10)]
BASE = ["num_only", "llm_only", "llm_then_num", "num_then_llm"]
EARLY = ["num_step100", "init_step100"]
DRAWS = 50_000
SEED = 20261214


@cache
def datasets():
    return prepare_datasets(data.load(include_test=True))


def replay(task):
    """Return correctness vectors only. Use archived weights wherever available."""
    cohort, k, arch, seed = task
    ds = datasets()[arch]
    folder = RESULTS / COHORTS[cohort] / f"seed{seed}"
    if cohort.endswith("_astra"):
        other = COHORTS[cohort.replace("_astra", "_gemini")]
        check_pair(folder, RESULTS / other / folder.name)
    filename = f"round{k:02d}_params.npz"
    llm = weights(folder / "llm_from_init" / filename)
    post = weights(folder / "llm_after_num" / filename)
    num = weights(folder / "num_only.npz")

    def correct(p, split="dev"):
        x, y, mask = (ds[a + split[0]] for a in ("X", "y", "M"))
        return logits(p, x, mask, arch).argmax(axis=1) == y

    def fit(p, g):
        hp = {**ARCH_HPARAMS[arch], "G": g}
        return train_adamw(p, ds["Xp"], ds["yp"], seed=seed, M=ds["Mp"], arch=arch,
                           eval_fn=correct, eval_steps=[100], **hp)

    # Fresh AdamW, with identical order of minibatches for both initializations.
    _, baseline = fit(weights(folder / "theta0.npz"), 100)
    final = folder / "llm_then_num" / filename
    fitted, edited = fit(llm, 100 if final.exists() else ARCH_HPARAMS[arch]["G"])
    if final.exists():
        fitted = weights(final)
    params = dict(num_only=num, llm_only=llm, num_then_llm=post, llm_then_num=fitted)
    pred = {(split, name): correct(p, split) for split in N_EXAMPLES for name, p in params.items()}
    pred["dev", "num_step100"] = baseline["curve"][0][1]
    pred["dev", "init_step100"] = edited["curve"][0][1]
    return task, pred


def reconstruct(reference):
    tasks = [(row.cohort, row.k, row.arch, row.seed) for row in reference.itertuples()
             if row.split == "dev"]
    assert len(tasks) == len(set(tasks)) == 50
    with ProcessPoolExecutor(max_workers=4) as executor:
        replayed = {}
        for i, ((c, k, arch, seed), pred) in enumerate(executor.map(replay, tasks), 1):
            replayed[c, k, seed] = pred
            if i % 10 == 0:
                print(f"Completed {i}/{len(tasks)} seed-runs", flush=True)
    matrices = {}
    for c, k in PANEL:
        prefix = f"{c}__k{k}"
        seeds = sorted(seed for name, depth, seed in replayed if (name, depth) == (c, k))
        matrices[prefix + "__seeds"] = np.array(seeds)
        for split, method in replayed[c, k, seeds[0]]:
            matrices[f"{prefix}__{split}__{method}"] = np.stack(
                [replayed[c, k, s][split, method] for s in seeds])
    return matrices


def audit(matrices, reference):
    """Keep archived correct counts alongside the uncompensated replay."""
    rows = []
    for r in reference.itertuples():
        prefix = f"{r.cohort}__k{r.k}"
        ids = matrices[prefix + "__seeds"].tolist()
        i = ids.index(r.seed)
        for method in BASE + (EARLY if r.split == "dev" else []):
            correct = matrices[f"{prefix}__{r.split}__{method}"][i]
            size = N_EXAMPLES[r.split]
            assert correct.shape == (size,) and correct.dtype == bool
            original = getattr(r, method)
            old, new = round(size * original), int(correct.sum())
            assert abs(old / size - original) < 1e-12
            rows.append(dict(cohort=r.cohort, k=r.k, split=r.split, seed=r.seed,
                             method=method, n_sentences=size, reference_correct=old,
                             replay_correct=new, delta_correct=new-old))
    df = pd.DataFrame(rows)
    assert len(df) == 500
    df.to_csv(OUT / "crossed_audit.csv", index=False)
    changed = df[df.delta_correct != 0]
    print("Endpoint differences from report_analysis/per_seed.csv\n" + changed.to_string(index=False))
    # Known machine-specific replay difference. Do not impute the missing label.
    for r in changed.itertuples():
        if (r.cohort, r.k, r.split, r.seed, r.method, r.delta_correct) != (
                "r3_gemini", 2, "test", 3, "llm_then_num", -1):
            raise ValueError(f"Unexpected replay discrepancy: {r}")
    return df


def multinomial_counts(rng, n, draws):
    """Frequency of each index in each independent size-n bootstrap sample."""
    sample = rng.integers(0, n, size=(draws, n))
    sample += n * np.arange(draws)[:, None]
    return np.bincount(sample.ravel(), minlength=n * draws).reshape(draws, n).astype(np.float32)


def paired_effects(matrices, counts, split):
    """Yield replayed binary contrasts with matching reference point estimates."""
    methods = BASE + (EARLY if split == "dev" else [])
    panel, refs = {}, {}
    for cohort, k in PANEL:
        tag = f"{cohort}__k{k}"
        subset = counts[(counts.cohort == cohort) & (counts.k == k) & (counts.split == split)]
        ref = subset.pivot(index="seed", columns="method", values="reference_correct")
        ids = tuple(matrices[tag + "__seeds"])
        assert tuple(ref.index) == ids
        panel[cohort, k] = {m: matrices[f"{tag}__{split}__{m}"].astype(np.int8) for m in methods}
        refs[cohort, k] = ref.mean(axis=0) / N_EXAMPLES[split]
        for name, (left, right) in DIFFS.items():
            if left not in methods:
                continue
            x = panel[cohort, k][left] - panel[cohort, k][right]
            reference = refs[cohort, k][left] - refs[cohort, k][right]
            yield cohort, k, name, ids, x, reference
    for arch in ["r3", "r4"]:
        a, g = f"{arch}_astra", f"{arch}_gemini"
        ids = tuple(matrices[f"{a}__k2__seeds"])
        assert tuple(matrices[f"{g}__k2__seeds"]) == ids
        diff = {m: panel[a, 2][m] - panel[g, 2][m] for m in methods}
        reference = refs[a, 2] - refs[g, 2]
        assert not diff["num_only"].any() and (split != "dev" or not diff["num_step100"].any())
        for name, (left, right) in DIFFS.items():
            if left in methods:
                diff[name] = diff[left] - diff[right]
                reference[name] = reference[left] - reference[right]
        for name in ["llm_only", "llm_then_num", "num_then_llm", "init_step100",
                     "init_minus_post", "training_after_edit"]:
            if name in diff:
                yield f"{arch}_astra_minus_gemini", 2, name, ids, diff[name], reference[name]


def bootstrap(matrices, counts):
    """Paired Cartesian resamples, with two one-factor comparisons for sensitivity.

    Each split has a common sequence of sampled sentence IDs, and each seed set
    has a common sequence of sampled seed IDs. There is no pooling across rungs.
    Multiplication by the frequency matrices is equivalent to indexing all the
    resampled cells, but much faster. All counts fit exactly in float32.
    """
    rows = []
    for split, size in N_EXAMPLES.items():
        col_rng = np.random.default_rng([SEED, size])
        contrasts = list(paired_effects(matrices, counts, split))
        seed_counts = {}
        for _, _, _, ids, _, _ in contrasts:
            if ids not in seed_counts:
                rng = np.random.default_rng([SEED, *ids])
                seed_counts[ids] = multinomial_counts(rng, len(ids), DRAWS)
        # Rows of stacked matrix = contrast × seed, with common sentence columns.
        values = np.concatenate([c[4] for c in contrasts]).astype(np.float32)
        out = np.empty((len(contrasts), 3, DRAWS), dtype=float)
        block = 512
        for i in range(0, DRAWS, block):
            b = slice(i, min(i + block, DRAWS))
            cols = multinomial_counts(col_rng, size, b.stop-i)
            sampled = cols @ values.T
            start = 0
            for j, (_, _, _, ids, x, _) in enumerate(contrasts):
                n = len(ids)
                assert x.shape == (n, size)
                sums = sampled[:, start:start+n]
                start += n
                w = seed_counts[ids][b]
                out[j, 0, b] = (sums * w).sum(axis=1)
                out[j, 1, b] = sums.sum(axis=1)
                out[j, 2, b] = w @ x.sum(axis=1)
            assert start == values.shape[0]
        for j, (cohort, k, name, ids, x, reference) in enumerate(contrasts):
            for label, sampled in zip(("seeds_and_sentences", "sentences_only", "seeds_only"), out[j]):
                draws = sampled / x.size
                lo, hi = np.quantile(draws, [0.025, 0.975])
                rows.append(dict(cohort=cohort, k=k, split=split, contrast=name, resample=label,
                                 n_seeds=len(ids), n_sentences=size, reference_mean=reference,
                                 mean=x.mean(), bootstrap_se=draws.std(ddof=1), ci_low=lo, ci_high=hi,
                                 draws=DRAWS, rng_seed=SEED))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "crossed.csv", index=False)
    show = table.query("resample == 'seeds_and_sentences'")
    print(show[["cohort", "k", "split", "contrast", "mean", "ci_low", "ci_high"]].round(5).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="Use verified correctness matrices")
    opt = parser.parse_args()
    if not read(ROOT / "protocol.json")["status"].startswith("FROZEN"):
        raise ValueError("Unfrozen test split")
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RESULTS / "report_analysis/per_seed.csv")
    ref = df[df.k.isin([2, 10])].copy()
    matrices = weights(PRED) if opt.reuse else reconstruct(ref)
    counts = audit(matrices, ref)
    if not opt.reuse:
        np.savez_compressed(PRED, **matrices)
    print(f"Verified {len(counts)} counts in {PRED.name}", flush=True)
    bootstrap(matrices, counts)


if __name__ == "__main__":
    main()
