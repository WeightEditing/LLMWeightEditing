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
from scripts import report_by_editor as editors  # noqa: E402


class TestInference(unittest.TestCase):
    def test_separate_editors(self):
        data = pd.read_csv(ri.RESULTS / "report_analysis/per_seed.csv").query("k in [2,10]")
        rungs = pd.read_csv(editors.OUT / "rungs.csv")
        panels = pd.read_csv(editors.OUT / "panels.csv")
        blocks = pd.read_csv(editors.OUT / "blocks.csv")
        contrasts = pd.read_csv(editors.OUT / "interactions.csv")
        self.assertEqual((len(rungs), len(panels), len(contrasts)), (16, 8, 4))
        for row in rungs.itertuples():
            g = data[(data.cohort == row.cohort) & (data.k == row.k) & (data.split == row.split)]
            change = np.rint((g.llm_then_num-g.num_then_llm)*ri.N_EXAMPLES[row.split]).astype(int)
            self.assertEqual(set(g.editor), {row.editor})
            self.assertEqual(ri.sign_flip(change), row.p)
            self.assertEqual((sum(change>0), sum(change==0), sum(change<0)), (row.wins,row.ties,row.losses))
            self.assertAlmostEqual(100*g.init_minus_post.mean(), row.effect_pp)
            self.assertEqual(g[editors.METHODS].mean().idxmax(), row.ranking.split(" > ")[0])
        for row in panels.itertuples():
            g = data[(data.k == 2) & data.cohort.isin(editors.PANELS[row.panel]) & (data.split == row.split)]
            self.assertEqual(set(g.editor), {row.editor})
            wide = g.pivot(index="seed", columns="cohort", values="init_minus_post")
            contrib = 100*wide.div(wide.count()).sum(axis=1)/len(wide.columns)
            b = blocks[(blocks.panel == row.panel) & (blocks.split == row.split)].set_index("seed")
            np.testing.assert_allclose(b.loc[contrib.index, "contribution_pp"], contrib, atol=1e-10)
            signs = np.array(list(product([-1,1], repeat=len(contrib))))
            self.assertAlmostEqual(contrib.sum(), row.effect_pp)
            self.assertAlmostEqual(np.mean(abs(signs @ contrib.values) >= abs(contrib.sum())-1e-10), row.seed_flip_p)
        for editor, g in rungs.query("k==2").groupby("editor"):
            for _, part in g.groupby("split"):
                np.testing.assert_allclose(part.holm_rungs, ri.holm(part.p))
            means = panels[panels.editor == editor]
            np.testing.assert_allclose(np.r_[g.holm_all_order, means.holm_all_order],
                                       ri.holm(np.r_[g.p, means.seed_flip_p]))
        for row in contrasts.itertuples():
            g = data[(data.k==2) & (data.split==row.split) & data.cohort.str.startswith(row.rung.lower())]
            by_seed = g.pivot(index="seed", columns="editor", values="init_minus_post")
            self.assertEqual(by_seed.shape, (8,2))
            diff = by_seed.Gemini - by_seed.Astra
            self.assertAlmostEqual(100*diff.mean(), row.effect_pp)
            self.assertEqual(ri.sign_flip(np.rint(diff*ri.N_EXAMPLES[row.split])), row.p)
        np.testing.assert_allclose(contrasts.holm4, ri.holm(contrasts.p))
        tied = rungs.query("k==10 and split=='dev'").iloc[0].ranking.split(" > ")[1]
        self.assertEqual(set(tied.split(" = ")), {"num_only", "num_then_llm"})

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
