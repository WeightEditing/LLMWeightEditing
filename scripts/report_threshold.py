"""Can changing only the decision threshold mimic the Astra R4 recall shift?

For each edited model, reproduce the hybrid's positive rate on development.
No test examples or labels are used to choose thresholds. This retrospective
diagnostic requires a fitted hybrid and is not a proposed training shortcut.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.report_crossed import COHORTS, RESULTS, PRED, datasets, weights, logits  # noqa: E402

OUT = RESULTS / "report_decisions"


def closest_threshold(margin, n_positive):
    """Predict positive iff margin > t. For a tie choose the cut nearest zero."""
    ordered = np.sort(np.asarray(margin, dtype=np.float64))
    cuts = np.unique(np.r_[ordered, np.nextafter(ordered, -np.inf), 0.])
    n = len(ordered) - np.searchsorted(ordered, cuts, side="right")
    return cuts[np.lexsort((np.abs(cuts), np.abs(n-n_positive)))[0]]


def main():
    cohort = "r4_astra"
    ds = datasets()["attn640"]
    folder = RESULTS/COHORTS[cohort]
    out = []
    with np.load(PRED) as matrices:
        for seed in range(8):
            path = folder/f"seed{seed}"
            models = [weights(path/m/"round02_params.npz") for m in ("llm_from_init", "llm_then_num")]
            for split in ("dev","test"):
                x, y, mask = [ds[k+split[0]] for k in ("X","y","M")]
                margins = []
                for p, m in zip(models, ("llm_only","llm_then_num")):
                    z = logits(p,x,mask,"attn640").astype(np.float64)
                    margin = z[:,1]-z[:,0]
                    np.testing.assert_array_equal((margin>0)==y, matrices[f"{cohort}__k2__{split}__{m}"][seed])
                    margins.append(margin)
                edit, fit = margins
                if split == "dev":
                    cut = closest_threshold(edit, (fit>0).sum())
                changed = (edit>0) != (fit>0)
                for method, margin, threshold in (("edit_only",edit,0.), ("shift_only",edit,cut),
                                                  ("edit_first",fit,0.)):
                    pred = margin>threshold
                    out.append(dict(seed=seed, split=split, method=method, threshold=threshold,
                                    positive_pct=100*pred.mean(), accuracy_pct=100*(pred==y).mean(),
                                    positive_recall=100*pred[y==1].mean(), negative_recall=100*(~pred[y==0]).mean(),
                                    auc=roc_auc_score(y,margin), hybrid_changes=changed.sum(),
                                    reproduced_changes=(changed & (pred==(fit>0))).sum(),
                                    disagreements=(pred!=(fit>0)).sum()))
    df = pd.DataFrame(out)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT/"threshold.csv", index=False, float_format="%.15g")
    print(df.groupby(["split","method"]).mean().round(5).to_string())
    print(df.query("method=='shift_only'").groupby("split")[["hybrid_changes","reproduced_changes","disagreements"]].sum())


if __name__ == "__main__":
    main()
