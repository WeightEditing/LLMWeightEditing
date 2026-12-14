"""Offline inference for the order study, after report_analysis.py and report_crossed.py.

All effects/intervals below are in percentage points. The primary frozen endpoint
and original seven-pair family retain their original roles. Aggregates, wider
multiplicity scopes and case-sampling checks are retrospective sensitivity analyses.
"""
from __future__ import annotations

from itertools import product
from math import lcm
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest, ttest_1samp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.report_analysis import COHORTS, DIFFS, N_EXAMPLES, RESULTS  # noqa: E402

OUT = RESULTS / "report_inference"
ALL = tuple(COHORTS)
PANELS = {
    "all_seven": ALL,
    "without_pilot": tuple(c for c in ALL if c != "r2_gemini"),
    "matched_r3_r4": tuple(c for c in ALL if c.startswith(("r3_", "r4_"))),
}
DRAWS, RNG = 50_000, 91734


def holm(p):
    """Monotone step-down adjusted p-values in original order."""
    p = np.asarray(p)
    idx = np.argsort(p)
    adjusted = np.empty_like(p, dtype=float)
    adjusted[idx] = np.minimum(1, np.maximum.accumulate(p[idx] * np.arange(len(p), 0, -1)))
    return adjusted


def sign_flip(x):
    """Two-sided enumeration. Integer inputs protect exact ties."""
    signed = np.asarray(x, dtype=np.int64)
    combinations = np.asarray(list(product((-1, 1), repeat=len(x))))
    return np.mean(np.abs(combinations @ signed) >= abs(signed.sum()))


def sentence_test(total):
    """Sign-flip the sum over fixed seeds for each whole sentence.

    The sum of positive magnitudes has a weighted Bernoulli distribution.
    Convolve one binomial distribution per distinct nonzero magnitude. This
    tests sentence exchangeability with realized trained classifiers fixed.
    """
    x = np.asarray(total, dtype=np.int64)
    mass = np.array([1.])
    for size, n in zip(*np.unique(abs(x[x != 0]), return_counts=True)):
        part = np.zeros(n * size + 1)
        part[::size] = binom.pmf(np.arange(n + 1), n, .5)
        mass = np.convolve(mass, part)
    assert np.isclose(mass.sum(), 1)
    extreme = abs(2 * np.arange(len(mass)) - (len(mass) - 1)) >= abs(x.sum())
    return min(1., mass[extreme].sum())


def single_tests(df, mat):
    rows = []
    for (cohort, k, split), g in df.groupby(["cohort", "k", "split"], sort=False):
        n = N_EXAMPLES[split]
        for label, (x, y) in DIFFS.items():
            if g[label].isna().any():
                continue
            v = np.rint(g[label].to_numpy() * n).astype(int)
            prefix = f"{cohort}__k{k}__{split}__"
            d = mat[prefix + x].astype(np.int8) - mat[prefix + y]
            assert np.array_equal(mat[f"{cohort}__k{k}__seeds"], g.seed.values)
            used = np.count_nonzero(v)
            seed_loo = 100 * (v.sum() - v) / (len(v)-1) / n
            rows.append(dict(cohort=cohort, k=k, split=split, contrast=label, n=len(g),
                             effect_pp=100*v.mean()/n, replay_pp=100*d.mean(),
                             wins=(v > 0).sum(), ties=(v == 0).sum(), losses=(v < 0).sum(),
                             loo_low_pp=seed_loo.min(), loo_high_pp=seed_loo.max(),
                             seed_flip_p=sign_flip(v), smallest_p=min(1, 2**(1-int(used))),
                             seed_sign_p=binomtest(int((v > 0).sum()), int(used)).pvalue if used else 1.,
                             seed_t_p=ttest_1samp(v, 0).pvalue if np.ptp(v) else np.nan,
                             sentence_flip_p=sentence_test(d.sum(axis=0))))
    detail = pd.DataFrame(rows)
    k2 = detail.k == 2
    assert k2.sum() == 63
    for _, batch in detail[k2].groupby(["split", "contrast"]):
        assert len(batch) == 7
        for test in ("seed_flip", "seed_sign", "seed_t", "sentence_flip"):
            # A zero sample variance makes the t test undefined. Reserve the
            # slot in the family but report no adjusted value for that test.
            p = batch[test+"_p"]
            detail.loc[batch.index, test+"_holm7"] = np.where(
                p.isna(), np.nan, holm(p.fillna(1.)))
    detail.loc[k2, "seed_flip_holm63"] = holm(detail.loc[k2, "seed_flip_p"])
    check = pd.read_csv(RESULTS / "report_analysis/contrasts.csv").dropna(subset=["p_holm"])
    ref = detail.merge(check, on=["cohort","k","split","contrast"])
    assert len(ref) == 7 and np.allclose(ref.seed_flip_holm7, ref.p_holm)
    return detail


def draw_counts(rng, batch, n):
    ids = rng.integers(0, n, (batch, n))
    bins = (ids + np.arange(batch)[:, None] * n).ravel()
    return np.bincount(bins, minlength=batch*n).reshape(batch, n)


def crossed(contributions, groups, seed):
    """Resample seed IDs jointly within coverage groups, sentences globally.

    Input contains weighted contributions, not means, shaped contrast × seed ×
    sentence. Each seed has expected multiplicity one. Independent samples for
    different coverage groups preserve the exact number of seeds in each cell.
    """
    n_contrast, n_ids, n_sent = contributions.shape
    assert sorted(np.concatenate(groups).tolist()) == list(range(n_ids))
    rng = np.random.default_rng(seed)
    maps = contributions.reshape(-1, n_sent).T.copy()
    samples = np.empty((DRAWS, n_contrast))
    for i in range(0, DRAWS, 256):
        batch = min(256, DRAWS - i)
        sentence_weights = draw_counts(rng, batch, n_sent) / n_sent
        seed_weights = np.empty((batch, n_ids))
        for indices in groups:
            seed_weights[:, indices] = draw_counts(rng, batch, len(indices))
        by_seed = (sentence_weights @ maps).reshape(batch, n_contrast, n_ids)
        samples[i:i+batch] = np.einsum("bci,bi->bc", by_seed, seed_weights)
    return 100 * np.quantile(samples, [.025, .975], axis=0)


def panel_statistics(df, mat, panels, contrasts):
    """Equal-weight means for explicit sets of cohorts, before multiplicity correction."""
    rows, blocks, omissions = [], [], []
    for pn, (panel, cells) in enumerate(panels.items()):
        for sn, split in enumerate(N_EXAMPLES):
            g = df[(df.k == 2) & (df.split == split) & df.cohort.isin(cells)]
            n = N_EXAMPLES[split]
            ids = np.sort(g.seed.unique())
            labels = [k for k in contrasts if not g[k].isna().any()]
            m = np.zeros((len(labels), len(ids), n))
            # All members of a seed block receive a common sign. Weight each
            # cohort equally, independent of its number of seeds.
            denom = lcm(*g.groupby("cohort").size()) * len(cells)
            signatures = []
            for i, s in enumerate(ids):
                signatures.append(tuple(sorted(g.loc[g.seed == s, "cohort"])))
            groups = [np.array([i for i, v in enumerate(signatures) if v == sig])
                      for sig in dict.fromkeys(signatures)]
            for c in cells:
                prefix = f"{c}__k2__"
                seeds = mat[prefix + "seeds"]
                w = 1 / (len(cells) * len(seeds))
                for j, label in enumerate(labels):
                    left, right = DIFFS[label]
                    key = prefix + split + "__"
                    delta = mat[key+left].astype(np.int8) - mat[key+right]
                    m[j, np.searchsorted(ids, seeds)] += w * delta
            lo, hi = crossed(m, groups, RNG + pn * 10 + sn)
            for j, label in enumerate(labels):
                wide = g.pivot(index="seed", columns="cohort", values=label).loc[ids] * n
                counts = wide.round()
                assert (counts - wide).abs().max().max() < 1e-8
                multiplier = denom // (len(cells) * counts.count())
                weighted = counts.mul(multiplier).sum(axis=1).astype(np.int64)
                replay = np.rint(m[j].sum(axis=1)*denom).astype(np.int64)
                point = 100*weighted.sum()/denom/n
                assert np.isclose(point, 100*g.groupby("cohort")[label].mean().mean())
                meta = dict(panel=panel, split=split, contrast=label)
                for s, val in weighted.items():
                    blocks.append(dict(**meta, seed=s, contribution_pp=100*val/denom/n,
                                       cells=int(counts.loc[s].count())))
                omissions_here = []
                for unit, keys in (("seed", ids), ("cohort", cells)):
                    for key in keys:
                        reduced = g[g[unit] != key]
                        estimate = 100*reduced.groupby("cohort")[label].mean().mean()
                        omissions_here.append(dict(**meta, omitted=unit, key=key, effect_pp=estimate))
                omissions.extend(omissions_here)
                rows.append(dict(**meta, n_blocks=len(ids), positive_blocks=int((weighted>0).sum()),
                                 effect_pp=point, replay_pp=100*m[j].sum(axis=0).mean(),
                                 low_pp=lo[j], high_pp=hi[j], seed_flip_p=sign_flip(weighted),
                                 replay_seed_flip_p=sign_flip(replay), draws=DRAWS, rng=RNG+pn*10+sn))
    return pd.DataFrame(rows), pd.DataFrame(blocks), pd.DataFrame(omissions)


def pooled(df, mat):
    """Reproduce the historical pooled analysis. The revised paper uses report_by_editor.py."""
    agg, blocks, omissions = panel_statistics(df, mat, PANELS, DIFFS)
    assert len(agg) == 27
    agg["holm27"] = holm(agg.seed_flip_p)
    return agg, blocks, omissions


def main():
    with np.load(OUT / "crossed_predictions.npz") as z:
        mat = dict(z)
    df = pd.read_csv(RESULTS / "report_analysis/per_seed.csv").query("k in [2,10]")
    detail = single_tests(df, mat)
    agg, blocks, omissions = pooled(df, mat)
    # A broad sensitivity family across all K=2 primary-method results here.
    sel = detail.k == 2
    adjusted = holm(np.r_[detail.loc[sel, "seed_flip_p"], agg.seed_flip_p])
    detail.loc[sel, "holm90"] = adjusted[:sel.sum()]
    agg["holm90"] = adjusted[sel.sum():]
    editors = pd.read_csv(RESULTS / "report_analysis/editors.csv").query("k==2").copy()
    assert len(editors) == 22
    editors["holm22"] = holm(editors.p)
    for name, data in (("individual", detail), ("panel", agg), ("block_contributions", blocks),
                       ("omit_one", omissions), ("editor_comparisons", editors)):
        data.to_csv(OUT / (name+".csv"), index=False, float_format="%.12g")
    print(agg.query("contrast == 'init_minus_post'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
