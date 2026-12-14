"""Check manuscript numbers against the archived and replayed results. No API calls."""
import json
from pathlib import Path
import re
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT = (ROOT / "REPORT.md").read_text()
RESULTS = ROOT / "results"
PANEL = pd.read_csv(RESULTS / "report_analysis/means.csv")
COHORTS = ["R1 Gemini", "R2 Claude", "R2 Gemini", "R3 Gemini", "R3 Astra", "R4 Gemini", "R4 Astra"]


def table(num):
    block = REPORT.split(f"**Table {num}.**")[1].split("\n\n")[1]
    return [[s.strip().strip("*").replace("−", "-") for s in line.strip("|").split("|")]
            for line in block.splitlines()[2:]]


class TestManuscript(unittest.TestCase):
    def test_main(self):
        raw = json.loads((RESULTS / "main/summary_with_test.json").read_text())["aggregate"]["test"]
        expected = []
        for method in ["num_only", "llm_only", "llm_then_num", "num_then_llm"]:
            scores = raw[method]
            cells = []
            for metric in ("acc", "f1", "ce"):
                cells.append(" ± ".join(f"{v:.4f}" if metric == "ce" else f"{v*100:.2f}"
                                       for v in (scores[metric]["mean"], scores[metric]["sd"])))
            expected.append(cells)
        self.assertEqual([row[1:] for row in table(2)], expected)

    def test_order(self):
        expected = []
        for name in COHORTS:
            subset = PANEL[(PANEL.cohort == name.lower().replace(" ", "_")) & (PANEL.k == 2)]
            scores = subset.set_index("split")
            cells = [*name.split(), str(scores.loc["dev", "n"])]
            for method in ("num_only", "llm_only", "llm_then_num", "num_then_llm"):
                cells.append(" / ".join(f"{scores.loc[s, method]*100:.2f}" for s in ("dev", "test")))
            expected.append(cells)
        self.assertEqual(table(3), expected)

    def test_interventions(self):
        pre = pd.read_csv(RESULTS / "report_lexical/summary.csv", index_col="cohort")
        trained = pd.read_csv(RESULTS / "report_lexical/retrained.csv", index_col="cohort")
        post = pd.read_csv(RESULTS / "report_diagnostics/post.csv").query("split=='dev'").set_index("cohort")
        expected = []
        for name in COHORTS:
            a, b, c = pre.loc[name], trained.loc[name], post.loc[name]
            expected.append([*name.split(), f"{100*a.dev_acc_mean:.2f}", f"{100*a.shuffled_dev_acc_mean:.2f}",
                             f"{a.drop_pp_mean:.2f} ± {a.drop_pp_sd:.2f}", f"{b.drop_pp:.2f} ± {b.sd_pp:.2f}",
                             f"{c.delta_pp_mean:+.2f}", f"{c.delta_ce_mean:+.4f}"])
        self.assertEqual(table(4), expected)
        attention = pd.read_csv(RESULTS / "report_diagnostics/r4_attention.csv")
        expected = []
        for name in ("Random", "Gemini", "Astra"):
            cohort = "R4 Astra" if name == "Astra" else "R4 Gemini"
            method = "num_only" if name == "Random" else "llm_then_num"
            df = attention[(attention.condition == method) & (attention.cohort == cohort)].set_index("split")
            expected.append([name] + [f"{r.delta_pp_mean:+.2f} ± {r.delta_pp_std:.2f}"
                                      for _, r in df.loc[["dev", "dev_neg", "test", "test_neg"]].iterrows()])
        self.assertEqual(table(5), expected)

    def test_structure(self):
        self.assertTrue(REPORT.startswith("# Custom project"))
        self.assertIn("## Contributions", REPORT.split("## References")[0])
        names = re.findall(r"!\[.*?\]\((figures/[^)]+)\)", REPORT)
        self.assertEqual(len(names), 3)
        for name in names:
            self.assertTrue((ROOT / name).exists())
            self.assertTrue((ROOT / name).with_suffix(".pdf").exists())
        body, refs = REPORT.split("## References")
        self.assertEqual(set(re.findall(r"\[(\d+)\]", body)), set(re.findall(r"^\[(\d+)\]", refs, re.M)))


if __name__ == "__main__":
    unittest.main()
