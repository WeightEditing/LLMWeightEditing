"""Verify the decision and threshold diagnostics independently of the paper."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import report_decisions as rd  # noqa: E402
from scripts.report_threshold import closest_threshold  # noqa: E402


class TestDecisions(unittest.TestCase):
    def test_transitions(self):
        df = pd.read_csv(rd.OUT/"changes.csv")
        self.assertEqual(len(df), 2*2*2*8*3)
        idx = ["editor", "rung", "split", "seed"]
        all_cases = df.query("subset=='all'").set_index(idx).sort_index()
        parts = df.query("subset!='all'").groupby(idx).sum(numeric_only=True)
        for name in ["fixed", "broken", "net", "n"]:
            pd.testing.assert_series_equal(all_cases[name], parts[name])
        np.testing.assert_allclose((df.after_pct-df.before_pct)*df.n/100, df.fixed-df.broken, atol=1e-7)
        r4 = df.query("split=='test' and rung=='R4' and editor=='Astra'")
        self.assertEqual(r4.groupby("subset").net.sum().to_dict(),
                         {"all":14, "positive":935, "negative":-921})
        self.assertTrue((r4.query("subset=='positive'").net>0).all())
        self.assertTrue((r4.query("subset=='negative'").net<0).all())
        total = r4.query("subset=='all'")
        self.assertEqual((total.fixed.sum(), total.broken.sum()), (1041,1027))

    def test_matching(self):
        df = pd.read_csv(rd.OUT/"shared_seeds.csv")
        self.assertEqual(len(df), 64)
        with np.load(rd.PRED) as m:
            for r in df.itertuples():
                tag = lambda ed: f"{r.rung.lower()}_{ed}__k2__{r.split}__"
                a = m[tag("astra")+"llm_only"][r.seed]
                b = m[tag("gemini")+"llm_only"][r.seed]
                n = m[tag("gemini")+"num_only"][r.seed]
                selected = (a==b) & (a!=n) & (a==(r.subset=="both_right"))
                self.assertEqual(selected.sum(),r.n)
                for editor in ("gemini","astra"):
                    mean = m[tag(editor)+"llm_then_num"][r.seed][selected].mean()
                    self.assertAlmostEqual(100*mean, getattr(r,editor+"_pct"))
        v = df.query("rung=='R3'")
        self.assertTrue(((v.gemini_pct > v.astra_pct)==(v.subset=="both_right")).all())

    def test_conditional_bootstrap(self):
        rng = np.random.default_rng(131)
        shape = (5,50)
        mask, a, b = [rng.random(shape)>.4 for _ in range(3)]
        draws = 63
        low, high = rd.conditional_intervals(mask,a,b,draws)
        seeds = np.random.default_rng([rd.SEED,*range(5)]).integers(5,size=(draws,5))
        cols = np.random.default_rng([rd.SEED,50]).integers(50,size=(draws,50))
        sample = []
        for ids, j in zip(seeds,cols):
            x,y = [np.mean([100*z[s,j][mask[s,j]].mean() for s in ids]) for z in (a,b)]
            sample.append([x,y,x-y])
        np.testing.assert_allclose([low,high], np.quantile(sample,[.025,.975],axis=0), atol=1e-5)

    def test_threshold(self):
        vals = np.array([-.45,-.25,-.25,-.25,.2,.25])
        for target in range(len(vals)+1):
            t = closest_threshold(vals,target)
            best = min(abs((vals>c).sum()-target) for c in [*vals, -1])
            self.assertEqual(abs((vals>t).sum()-target),best)
        d = pd.read_csv(rd.OUT/"threshold.csv")
        pd.testing.assert_series_equal(d.query("method=='shift_only' and split=='dev'").set_index("seed").threshold,
                                      d.query("method=='shift_only' and split=='test'").set_index("seed").threshold)
        t = d.query("split=='test'").pivot(index="seed",columns="method",values="auc")
        np.testing.assert_allclose(t.edit_only, t.shift_only)
        self.assertTrue((t.edit_first>t.edit_only).all())
        shift = d.query("method=='shift_only' and split=='test'").sum(numeric_only=True)
        self.assertEqual((shift.hybrid_changes, shift.reproduced_changes),(2068,1361))
        self.assertEqual(shift.disagreements-(shift.hybrid_changes-shift.reproduced_changes),788)


if __name__ == "__main__":
    unittest.main()
