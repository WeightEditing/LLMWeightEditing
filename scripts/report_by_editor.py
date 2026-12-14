"""Offline ordering analysis for the paper. Run after report_analysis.py and report_crossed.py."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import report_inference as ri  # noqa: E402
from scripts.report_analysis import COHORTS, RESULTS, check_pair, paired  # noqa: E402

OUT = RESULTS / "report_by_editor"
ORDER = "init_minus_post"
METHODS = ["llm_then_num", "num_then_llm", "llm_only", "num_only"]
GEMINI = tuple(f"r{i}_gemini" for i in range(1, 5))
ASTRA = ("r3_astra", "r4_astra")
PANELS = {"gemini_all": GEMINI, "gemini_no_pilot": (GEMINI[0], *GEMINI[2:]),
          "gemini_r3_r4": GEMINI[2:], "astra_r3_r4": ASTRA}


def by_rung(df, ci):
    rows = []
    for (cohort, k, split), g in df.groupby(["cohort", "k", "split"]):
        g = g.sort_values("seed")
        name = cohort.split("_")[1].title()
        assert not g.seed.duplicated().any() and set(g.editor) == {name}
        assert not g[METHODS].isna().any().any()
        delta = g.llm_then_num - g.num_then_llm
        np.testing.assert_allclose(delta, g[ORDER], atol=1e-12)
        p = paired(delta, split)
        bounds = ci.loc[cohort, k, split]
        np.testing.assert_allclose(p["mean"], bounds.reference_mean, atol=1e-12)
        # Rank by total correct counts to preserve exact ties (Claude K=10, dev).
        n_sent = ri.N_EXAMPLES[split]
        totals = (g[METHODS]*n_sent).round().astype(int).sum()
        means = totals / (len(g)*n_sent)
        rank = " > ".join(" = ".join(totals.index[totals == score])
                          for score in sorted(set(totals), reverse=True))
        rows.append(dict(editor=name, cohort=cohort, k=k, split=split, n=len(g),
                         **{m+"_pct": means[m]*100 for m in METHODS}, ranking=rank,
                         effect_pp=p["mean"]*100, low_pp=100*bounds.ci_low, high_pp=100*bounds.ci_high,
                         wins=p["wins"], ties=p["ties"], losses=p["losses"], p=p["p"]))
    table = pd.DataFrame(rows)
    table["holm_rungs"] = table.groupby(["editor", "k", "split"]).p.transform(ri.holm)
    return table.sort_values(["editor", "k", "split", "cohort"]).reset_index(drop=True)


def paired_editors(df, ci):
    # A direct interaction, never a pooled editor mean. The R2 main and pilot seeds differ.
    rows = []
    for rung, (gem, ast) in enumerate(zip(GEMINI[2:], ASTRA), 3):
        for seed in range(8):
            check_pair(RESULTS / COHORTS[ast] / f"seed{seed}", RESULTS / COHORTS[gem] / f"seed{seed}")
        for split in ri.N_EXAMPLES:
            subset = df[(df.split == split) & (df.k == 2)]
            a, b = (subset[subset.cohort == c].set_index("seed").sort_index() for c in (gem, ast))
            assert list(a.index) == list(b.index) == list(range(8))
            np.testing.assert_array_equal(a.num_only, b.num_only)
            d = paired(a[ORDER]-b[ORDER], split)
            # The archived crossed intervals use the opposite sign.
            old = ci.loc[f"r{rung}_astra_minus_gemini", 2, split]
            np.testing.assert_allclose(d["mean"], -old.reference_mean, atol=1e-12)
            rows.append(dict(rung=f"R{rung}", split=split, comparison="Gemini minus Astra",
                             n=d["n"], effect_pp=100*d["mean"], low_pp=-100*old.ci_high,
                             high_pp=-100*old.ci_low, wins=d["wins"], ties=d["ties"],
                             losses=d["losses"], p=d["p"]))
    out = pd.DataFrame(rows)
    out["holm4"] = ri.holm(out.p)
    return out


def within_editor(df, mat, table):
    # The eight shared IDs in R3 and R4 get a common sign within one editor.
    for cells in PANELS.values():
        assert len({c.split("_")[1] for c in cells}) == 1
    means, blocks, omitted = ri.panel_statistics(df, mat, PANELS, [ORDER])
    means.insert(0, "editor", means.panel.str.split("_").str[0].str.title())
    for m in means.itertuples():
        subset = table[(table.k == 2) & (table.split == m.split) & table.cohort.isin(PANELS[m.panel])]
        assert len(subset) == len(PANELS[m.panel]) and set(subset.editor) == {m.editor}
        np.testing.assert_allclose(subset.effect_pp.mean(), m.effect_pp)
    # Sensitivity family per editor: both splits, all K=2 rungs and that editor's summaries.
    for editor, indices in table[table.k == 2].groupby("editor").groups.items():
        use = means.editor == editor
        adjusted = ri.holm(np.r_[table.loc[indices, "p"], means.loc[use, "seed_flip_p"]])
        table.loc[indices, "holm_all_order"] = adjusted[:len(indices)]
        means.loc[use, "holm_all_order"] = adjusted[len(indices):]
    return means, blocks, omitted


def main():
    df = pd.read_csv(RESULTS / "report_analysis/per_seed.csv").query("k in [2, 10]")
    ci = pd.read_csv(ri.OUT / "crossed.csv").query(
        "contrast=='init_minus_post' and resample=='seeds_and_sentences'").set_index(["cohort","k","split"])
    table = by_rung(df, ci)
    matches = paired_editors(df, ci)
    with np.load(ri.OUT / "crossed_predictions.npz") as mat:
        means, blocks, omitted = within_editor(df, dict(mat), table)
    OUT.mkdir(exist_ok=True)
    for name, values in [("rungs", table), ("panels", means), ("blocks", blocks),
                         ("omissions", omitted), ("interactions", matches)]:
        values.to_csv(OUT / (name+".csv"), index=False, float_format="%.12g")
    print(table[["cohort","k","split","effect_pp","wins","p","holm_rungs","holm_all_order"]].to_string(index=False))
    print(means.to_string(index=False))
    print(matches.to_string(index=False))


if __name__ == "__main__":
    main()
