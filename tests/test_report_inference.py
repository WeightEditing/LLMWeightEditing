"""Offline tests for statistical calculations and the manuscript's numerical claims."""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import report_inference as ri  # noqa: E402


class TestInference(unittest.TestCase):
    def test_sentence_distribution(self):
        for counts in [[0, 0], [1, -2, 0, 3, 3], [-1, 5, 5, -3, 1, 2, -1, 0]]:
            expected = np.mean([abs(np.dot(s, counts)) >= abs(sum(counts))
                                for s in product([-1, 1], repeat=len(counts))])
            self.assertAlmostEqual(ri.sentence_test(counts), expected)
            self.assertAlmostEqual(ri.sign_flip(counts), expected)
        self.assertAlmostEqual(ri.sign_flip(np.ones(5)), .0625)
        np.testing.assert_allclose(ri.holm([.005, .003, .005, .6]), [.015, .012, .015, .6])

    def test_shared_resampling(self):
        # The same seed and sentence draws must leave proportional contrasts proportional.
        old = ri.DRAWS
        self.addCleanup(setattr, ri, "DRAWS", old)
        ri.DRAWS = 101
        rng = np.random.default_rng(184)
        x = np.array([[-.25, 0, .25], [0, .25, .25], [.5, .5, 0]])
        cols = rng.integers(0, 3, (101, 3))
        seeds = np.column_stack((rng.integers(0, 2, (101, 2)), np.full(101, 2)))
        expected = np.quantile(100*x[seeds[:, :, None], cols[:, None, :]].sum(1).mean(1), [.025, .975])
        bounds = ri.crossed(np.stack([x, 2*x]), [np.array([0, 1]), np.array([2])], 184)
        np.testing.assert_allclose(bounds, np.column_stack((expected, 2*expected)), atol=1e-12)

    def test_report_values(self):
        members = pd.read_csv(ri.OUT / "individual.csv")
        panel = pd.read_csv(ri.OUT / "panel.csv")
        blocks = pd.read_csv(ri.OUT / "block_contributions.csv")
        summaries = pd.read_csv(ri.OUT / "crossed.csv")
        self.assertEqual((len(members.query("k==2")), len(panel), len(summaries)), (63, 27, 282))
        frozen = summaries.query("k==10 and split=='test' and contrast=='init_minus_post' "
                                 "and resample=='seeds_and_sentences'").iloc[0]
        np.testing.assert_allclose([frozen["mean"], frozen.ci_low, frozen.ci_high],
                                   [.0103, -.0008, .0213], atol=.00005)
        for p in panel.itertuples():
            data = members.query("split==@p.split and contrast==@p.contrast and k==2")
            data = data[data.cohort.isin(ri.PANELS[p.panel])]
            self.assertAlmostEqual(data.effect_pp.mean(), p.effect_pp)
            self.assertAlmostEqual(data.replay_pp.mean(), p.replay_pp)
            b = blocks.query("split==@p.split and contrast==@p.contrast and panel==@p.panel")
            self.assertEqual(b.seed.nunique(), p.n_blocks)
            self.assertAlmostEqual(b.contribution_pp.sum(), p.effect_pp)
        main = panel.query("panel=='all_seven' and contrast=='init_minus_post'")
        np.testing.assert_allclose(main.seed_flip_p, 2/2048)
        np.testing.assert_allclose(main.holm27, 27*2/2048)
        np.testing.assert_allclose(main.holm90, 90*2/2048)
        self.assertGreater(members.seed_flip_holm7.min(), .05)


if __name__ == "__main__":
    unittest.main()
