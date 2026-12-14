"""Check the six pairwise comparisons without calling an editor."""
from itertools import combinations, product
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import report_pairs as rp  # noqa: E402


class PairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = pd.read_csv(rp.OUT / "test.csv")
        cls.reference = pd.read_csv(rp.rc.RESULTS / "report_analysis/per_seed.csv").query(
            "k == 2 and split == 'test'")

    def test_archived_scores(self):
        methods = {v: k for k, v in rp.METHODS.items()}
        all_pairs = {frozenset(ab) for ab in combinations(methods, 2)}
        self.assertEqual(len(self.pairs), 24)
        for (editor, rung), group in self.pairs.groupby(["editor", "rung"]):
            self.assertEqual({frozenset(ab) for ab in zip(group["first"], group.second)}, all_pairs)
            cohort = f"{rung}_{editor}".lower()
            g = self.reference[self.reference.cohort == cohort].sort_values("seed")
            self.assertEqual(list(g.seed), list(range(8)))
            for row in group.itertuples():
                x, y = (g[methods[key]].to_numpy() for key in (row.first, row.second))
                net = np.rint((x-y)*1821).astype(int)
                stored = [getattr(row, f"seed{s}_net_correct") for s in range(8)]
                np.testing.assert_array_equal(net, stored)
                self.assertAlmostEqual(100*(x-y).mean(), row.first_minus_second_pp)
                self.assertEqual((sum(net>0), sum(net==0), sum(net<0)), (row.wins, row.ties, row.losses))
                extremes = sum(abs(np.dot(net, s)) >= abs(net.sum()) for s in product([-1, 1], repeat=8))
                self.assertEqual(row.p_exact, extremes/256)
                self.assertEqual(row.p_exact, row.replay_p_exact)
                loo = [100*np.delete(x-y, i).mean() for i in range(8)]
                np.testing.assert_allclose([min(loo), max(loo)], [row.loo_low_pp, row.loo_high_pp])

    def test_adjustments(self):
        for keys, size in [(["editor", "rung"], 6), (["editor"], 12)]:
            for _, group in self.pairs.groupby(keys):
                self.assertEqual(len(group), size)
                running = 0.
                for i, row in enumerate(group.sort_values("p_exact").itertuples()):
                    running = max(running, min(1, row.p_exact * (size-i)))
                    self.assertAlmostEqual(getattr(row, f"holm_{size}"), running)
        self.assertEqual((self.pairs.holm_6 < .05).sum(), 7)
        self.assertEqual(self.pairs.holm_12.min(), .09375)

    def test_bootstrap_parity(self):
        old = pd.read_csv(rp.rc.OUT / "crossed.csv").query(
            "split=='test' and k==2 and resample=='seeds_and_sentences'").set_index(["cohort", "contrast"])
        labels = {(rp.METHODS[a], rp.METHODS[b]): label for label, (a, b) in rp.rc.DIFFS.items()
                  if a in rp.METHODS and b in rp.METHODS}
        checked = 0
        for row in self.pairs.itertuples():
            self.assertEqual(row.draws, 50_000)
            self.assertLess(row.ci_low_pp, row.ci_high_pp)
            if (row.first, row.second) in labels:
                cohort = f"{row.rung}_{row.editor}".lower()
                match = old.loc[cohort, labels[row.first, row.second]]
                np.testing.assert_allclose([row.ci_low_pp, row.ci_high_pp, row.replay_pp],
                                           100*match[["ci_low", "ci_high", "mean"]].to_numpy(float))
                checked += 1
        self.assertEqual(checked, 16)

    def test_crossed_draws(self):
        # Check the two-factor pairing by indexing small numbers of bootstrap samples explicitly.
        x = np.random.default_rng(123).integers(-1, 2, size=(2, 8, 1821))
        seeds = np.random.default_rng([rp.rc.SEED, *range(8)]).integers(0, 8, size=(25, 8))
        sentences = np.random.default_rng([rp.rc.SEED, 1821]).integers(0, 1821, size=(25, 1821))
        samples = np.array([x[:, i[:, None], j].mean(axis=(1, 2)) for i, j in zip(seeds, sentences)])
        np.testing.assert_allclose(rp.intervals(x, 25), 100*np.quantile(samples, [.025, .975], axis=0))


if __name__ == "__main__":
    unittest.main()
