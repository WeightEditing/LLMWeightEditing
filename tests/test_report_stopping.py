"""Offline checks for the Gemini two-round stopping sensitivity analysis."""
import csv
import json
from pathlib import Path
from statistics import mean
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import report_stopping as rs  # noqa: E402


class TestStopping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = json.loads(rs.SOURCE.read_text())
        cls.summary, cls.details = rs.compute(cls.archive)

    def test_archived_selections(self):
        self.assertEqual((len(self.summary), len(self.details)), (12, 72))
        for row in self.details:
            cfg = self.archive["configs"][rs.CONFIGS[row["rung"]]]
            for arm, (size, method) in rs.ARMS.items():
                data = cfg["per_N"][size]["per_seed"]
                seed = data[str(row["seed"])][method]
                if row["rule"] == "common_dev_ce":
                    curves = [r[method]["curve"] for r in data.values()]
                    i = min(range(len(rs.STEPS)), key=lambda i: mean(c[i]["dev"]["ce"] for c in curves))
                    expected = seed["curve"][i]
                else:
                    expected = seed["best_dev_ce" if row["rule"] == "individual_dev_ce" else "fixed_1000"]
                self.assertEqual(row[arm+"_step"], expected["step"])
                self.assertAlmostEqual(row[arm+"_pct"], 100 * expected["test"]["acc"])

    def test_selection_never_reads_test(self):
        curves = [[{"step": s, "dev": {"ce": 0.5, "acc": a}} for s, a in
                   [(0, 0.5), (50, 0.7), (100, 0.7)]]]
        for rule in ("individual_dev_ce", "common_dev_ce"):
            self.assertEqual(rs.select(curves, rule)[0]["step"], 50)

    def test_r4_and_saved_tables(self):
        r4 = {r["rule"]: r for r in self.summary if r["rung"] == "R4"}
        self.assertAlmostEqual(r4["fixed_1000"]["low_vs_num_pp"], -3.16447, places=5)
        self.assertEqual(r4["common_dev_ce"]["hybrid128_step"], 50)
        self.assertAlmostEqual(r4["common_dev_ce"]["low_vs_num_pp"], -0.65211, places=5)
        self.assertIsNone(r4["common_dev_ce"]["low_vs_num_p_raw"])
        selected = r4["individual_dev_ce"]
        self.assertEqual(selected["full_vs_low_wins"], 8)
        self.assertEqual(selected["full_vs_low_p_raw"], 2/256)
        self.assertEqual(selected["low_vs_edited_ties"], 2)
        self.assertAlmostEqual(selected["low_vs_edited_pp"], 0.14415, places=5)
        self.assertAlmostEqual(selected["low_vs_num_pp"], 0.03432, places=5)
        for filename, rows in [("summary", self.summary), ("per_seed", self.details)]:
            with (rs.OUT / (filename+".csv")).open(newline="") as f:
                saved = list(csv.DictReader(f))
            self.assertEqual(saved, [{k: "" if v is None else str(v) for k, v in r.items()} for r in rows])


if __name__ == "__main__":
    unittest.main()
