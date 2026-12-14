"""Decision-level changes after AdamW for the four matched K=2 cohorts. Offline."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.report_crossed import PRED, RESULTS, SEED, DRAWS, multinomial_counts  # noqa: E402
from scripts.report_analysis import COHORTS  # noqa: E402

OUT = RESULTS / "report_decisions"
EDITORS = ["Gemini", "Astra"]


def change(before, after):
    """All inputs are boolean correctness arrays on the same examples."""
    fixes = int((~before & after).sum())
    losses = int((before & ~after).sum())
    return dict(n=before.size, fixed=fixes, broken=losses, net=fixes-losses,
                before_pct=100*before.mean(), after_pct=100*after.mean(),
                changed_pct=100*(fixes+losses)/before.size)


def conditional_intervals(mask, gemini, astra, draws=DRAWS):
    """Paired percentage of correct predictions, conditional on a common subset per seed.

    Resample sentences once per draw across all seeds. Recompute denominators
    before averaging conditional accuracies with the resampled seed weights.
    """
    n, size = mask.shape
    counts = multinomial_counts(np.random.default_rng([SEED, *range(n)]), n, draws)
    rng = np.random.default_rng([SEED, size])
    x = np.stack([mask, gemini & mask, astra & mask]).reshape(-1, size).astype(np.float32)
    rates = np.empty((draws, 3))
    for i in range(0, draws, 512):
        b = slice(i, min(draws, i+512))
        sentences = multinomial_counts(rng, size, b.stop-i)
        totals = (sentences @ x.T).reshape(-1, 3, n)
        if np.any(totals[:, 0] == 0):
            raise ValueError("Empty conditional group")
        pct = 100 * (totals[:, 1:] / totals[:, :1] * counts[b, None, :]).sum(2) / n
        rates[b] = np.column_stack((pct, pct[:, 0]-pct[:, 1]))
    return np.quantile(rates, [.025, .975], axis=0)


def main():
    archive = {r["name"]: r for r in json.loads((RESULTS/"ext_trajectories/summary.json").read_text())["runs"]}
    with np.load(PRED) as saved:
        mat = dict(saved)
    labels = {}
    for filename, split in [("trainval", "dev"), ("test_HIDDEN", "test")]:
        with np.load(ROOT/"data/processed"/(filename+".npz")) as arrays:
            labels[split] = arrays["y_"+split]
    changes, shared, summary = [], [], []
    for rung in ("R3", "R4"):
        for split, y in labels.items():
            before, after, num = [], [], []
            for editor in EDITORS:
                code = f"{rung}_{editor}".lower()
                name = COHORTS[code]
                runs = (archive[name] if editor == "Gemini" else
                        json.loads((RESULTS/name/"summary_with_test.json").read_text()))["per_seed"]
                np.testing.assert_array_equal(mat[code+"__k2__seeds"], np.arange(8))
                key = f"{code}__k2__{split}__"
                start, end, baseline = [mat[key+m].astype(bool) for m in ("llm_only", "llm_then_num", "num_only")]
                assert start.shape == end.shape == baseline.shape == (8, len(y))
                before.append(start)
                after.append(end)
                num.append(baseline)
                for s in range(8):
                    data = runs[str(s)]["iso_rounds"]["2"]
                    for m, matrix in [("llm_only", start), ("llm_then_num", end)]:
                        offset = int(matrix[s].sum())-round(len(y)*data[m][split]["acc"])
                        if offset and (code, split, s, m, offset) != ("r3_gemini", "test", 3, "llm_then_num", -1):
                            raise ValueError("Unexpected replay difference")
                    for subset, ix in [("all", y>=0), ("negative", y==0), ("positive", y==1)]:
                        row = dict(editor=editor, rung=rung, split=split, seed=s, subset=subset,
                                   **change(start[s, ix], end[s, ix]))
                        if subset == "all":
                            row.update(before_ce=data["llm_only"][split]["ce"],
                                       after_ce=data["llm_then_num"][split]["ce"])
                        changes.append(row)
            # In a binary task equal correctness implies identical predictions.
            np.testing.assert_array_equal(num[0], num[1])
            for subset, mask in [("both_right", before[0] & before[1] & ~num[0]),
                                 ("both_wrong", ~before[0] & ~before[1] & num[0])]:
                count = mask.sum(1)
                rates = [100*(a & mask).sum(1)/count for a in after]
                meta = dict(rung=rung, split=split, subset=subset)
                for s in range(8):
                    shared.append(dict(**meta, seed=s, n=count[s], gemini_pct=rates[0][s], astra_pct=rates[1][s]))
                lo, hi = conditional_intervals(mask, *after)
                rec = dict(**meta, n_total=count.sum(), draws=DRAWS)
                for j, (method, values) in enumerate(zip(["gemini", "astra", "difference"],
                                                        [*rates, rates[0]-rates[1]])):
                    rec[method+"_mean"] = values.mean()
                    rec[method+"_low"] = lo[j]
                    rec[method+"_high"] = hi[j]
                summary.append(rec)
    OUT.mkdir(exist_ok=True)
    for filename, rows in [("changes", changes), ("shared_seeds", shared), ("shared", summary)]:
        pd.DataFrame(rows).to_csv(OUT/(filename+".csv"), index=False, float_format="%.12g")
    print(pd.DataFrame(summary).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
