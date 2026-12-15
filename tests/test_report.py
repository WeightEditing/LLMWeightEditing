"""Check manuscript numbers against the archived and replayed results. No API calls."""
import json
from pathlib import Path
import re
from statistics import mean
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT = (ROOT / "REPORT.md").read_text()
RESULTS = ROOT / "results"
PANEL = pd.read_csv(RESULTS / "report_analysis/means.csv")
COHORTS = ["R3 Gemini", "R3 Astra", "R4 Gemini", "R4 Astra"]


def table(num):
    block = REPORT.split(f"**Table {num}.**")[1].split("\n\n")[1]
    return [[s.strip().strip("*").replace("−", "-") for s in line.strip("|").split("|")]
            for line in block.splitlines()[2:]]


class TestManuscript(unittest.TestCase):
    def test_main(self):
        raw = json.loads((RESULTS / "main/summary_with_test.json").read_text())["aggregate"]["test"]
        expected = []
        for method in ["llm_then_num", "num_only", "num_then_llm", "llm_only"]:
            scores = raw[method]
            cells = []
            for metric in ("acc", "f1", "ce"):
                cells.append(" ± ".join(f"{v:.4f}" if metric == "ce" else f"{v*100:.2f}"
                                       for v in (scores[metric]["mean"], scores[metric]["sd"])))
            expected.append(cells)
        self.assertEqual([row[1:] for row in table("A1")], expected)

    def test_test_accuracy(self):
        expected = []
        for name in COHORTS:
            rung, editor = name.split()
            subset = PANEL[(PANEL.cohort == name.lower().replace(" ", "_")) &
                           (PANEL.k == 2) & (PANEL.split == "test")]
            self.assertEqual(len(subset), 1)
            row = subset.iloc[0]
            self.assertEqual(row.n, 8)
            arch = "R3 deep MLP" if rung == "R3" else "R4 attention"
            methods = ("num_only", "llm_only", "llm_then_num", "num_then_llm")
            expected.append([arch, editor, *(f"{row[m]*100:.2f}" for m in methods)])
        self.assertEqual(table(2), expected)

    def test_train_only_comparisons(self):
        """Check each highlighted accuracy against the six-test Holm adjustment."""
        pairs = pd.read_csv(RESULTS/"report_pairs/test.csv")
        gains = pairs[pairs.second == "Num only"].set_index(
            ["rung", "editor", "first"])
        self.assertTrue(gains.index.is_unique)
        scores = REPORT.split("**Table 2.**")[1].split("\n\n")[1].splitlines()[2:]
        self.assertEqual(len(gains), 12)
        self.assertEqual(len(scores), 4)
        for line in scores:
            arch, editor, baseline, *estimates = [s.strip() for s in line.strip("|").split("|")]
            for method, cell in zip(("LLM only", "LLM → Num", "Num → LLM"), estimates, strict=True):
                row = gains.loc[arch[:2], editor, method]
                self.assertEqual(baseline, f"{row.second_pct:.2f}")
                value = f"{row.first_pct:.2f}"
                positive = row.first_minus_second_pp > 0 and row.holm_6 < .05
                self.assertEqual(cell, f"**{value}**" if positive else value)
        self.assertEqual((gains.wins == 8).sum(), 5)
        self.assertEqual((gains.holm_6 < .05).sum(), 5)
        self.assertFalse((gains.holm_12 < .05).any())
        self.assertIn("figures/paper_train_only.png", REPORT)

    def test_low_data(self):
        scores = pd.read_csv(RESULTS/"report_stopping/summary.csv").query("rung=='R4'").set_index("rule")
        expected = [[f"{scores.loc[r,m]:.2f}" for m in ("num2048_pct","hybrid128_pct","hybrid2048_pct")]
                    for r in ("fixed_1000","common_dev_ce","individual_dev_ce")]
        self.assertEqual([row[1:] for row in table(4)], expected)
        self.assertIn(f"{scores.loc['individual_dev_ce','full_vs_low_pp']:.2f} pp", REPORT)

    def test_optimizer_comparison(self):
        checks = json.loads((RESULTS / "final_micro_checks.json").read_text())["block3_sgd_vs_adamw"]
        rows = checks["results"]["K=10"]["per_seed"]
        scores = json.loads((RESULTS / "ext_optimizers/summary.json").read_text())["main_mlp"]["K=10"]
        paragraph = REPORT.split("**Optimizer sensitivity.**")[1].split("\n\n")[0]
        gains = {}
        for opt in ("adamw", "sgd_mom"):
            units = [rows[str(seed)][opt]["survival"] for seed in range(5)]
            for u in units:
                self.assertCountEqual(u["edited_w1_units"], u["top2_idx"])
            for group, metric in [("top2_idx", "cos"), ("rest14_idx", "cos"), ("top2_idx", "norm_ratio")]:
                value = mean(u[f"per_unit_w1_{metric}"][j] for u in units for j in u[group])
                self.assertIn(f"{value:.3f}", paragraph)
            gains[opt] = {}
            for run in scores[opt]["per_seed"]:
                test = run["final"]["test"]
                gains[opt][run["seed"]] = test["llm_then_num"]["acc"] - test["num_only"]["acc"]
            self.assertIn(f"{100 * mean(gains[opt].values()):.2f} pp", paragraph)
        # With every paired gain difference positive, only two sign patterns are as extreme.
        self.assertTrue(all(gains["adamw"][s] > gains["sgd_mom"][s] for s in range(5)))
        self.assertIn(f"p={2 / 2**5:.4f}", paragraph)

    def test_shared_decisions(self):
        values = pd.read_csv(RESULTS/"report_decisions/shared.csv").query("split=='test'")
        expected = []
        for v in values.itertuples():
            expected.append(["R3 deep MLP" if v.rung=="R3" else "R4 attention",
                             "Both correct" if v.subset=="both_right" else "Both wrong",
                             f"{v.n_total:,}", f"{v.gemini_mean:.1f}", f"{v.astra_mean:.1f}",
                             f"{v.difference_mean:+.1f}", f"[{v.difference_low:.1f}, {v.difference_high:.1f}]"])
        self.assertEqual(table(3), expected)

    def test_order(self):
        values = pd.read_csv(RESULTS/"report_by_editor/rungs.csv").query("k==2").set_index(["cohort","split"])
        gaps = pd.read_csv(RESULTS/"report_by_editor/interactions.csv")
        expected = []
        for row in gaps.itertuples():
            gem, astra = [values.loc[(row.rung.lower()+"_"+editor,row.split),"effect_pp"]
                          for editor in ("gemini","astra")]
            self.assertAlmostEqual(gem - astra, row.effect_pp)
            expected.append(["R3 deep MLP" if row.rung=="R3" else "R4 attention",
                             "Test†" if row.split=="test" else "Dev",
                             f"{gem:+.2f}", f"{astra:+.2f}", f"{row.effect_pp:+.2f}",
                             f"[{row.low_pp:.2f}, {row.high_pp:.2f}]", f"{row.holm4:.3f}"])
        self.assertEqual(table(5), expected)

    def test_appendix(self):
        body, appendix = REPORT.split("## Appendix A.")
        self.assertIn("## References", body)
        self.assertIn("## 5 When does editing beat training from scratch?", body)
        self.assertIn("## 6 Which decisions", body)
        self.assertIn("## 7 When is an edited start", body)
        self.assertIn("**Table A1.**", appendix)
        self.assertIn("**Figure A1.**", appendix)
        self.assertNotIn("paper_frozen", body)
        self.assertIn("paper_frozen", appendix)

    def test_structure(self):
        self.assertTrue(REPORT.startswith("# Custom project"))
        self.assertIn("## Contributions", REPORT.split("## References")[0])
        names = re.findall(r"!\[.*?\]\((figures/[^)]+)\)", REPORT)
        self.assertEqual(len(names), 5)
        for name in names:
            self.assertTrue((ROOT / name).exists())
            self.assertTrue((ROOT / name).with_suffix(".pdf").exists())
        body, refs = REPORT.split("## References")
        self.assertEqual(set(re.findall(r"\[(\d+)\]", body)), set(re.findall(r"^\[(\d+)\]", refs, re.M)))


if __name__ == "__main__":
    unittest.main()
