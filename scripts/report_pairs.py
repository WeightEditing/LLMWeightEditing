"""Six exploratory K=2 test comparisons per R3/R4 editor and architecture.

Run after report_analysis.py and report_crossed.py. Archived scores supply
point estimates and seed tests. Replayed correctness matrices supply only
the pointwise crossed bootstrap intervals and explicitly named replay checks.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import report_crossed as rc  # noqa: E402
from scripts.report_inference import holm, sign_flip  # noqa: E402

OUT = rc.RESULTS / "report_pairs"
METHODS = {
    "llm_then_num": "LLM → Num",
    "num_then_llm": "Num → LLM",
    "llm_only": "LLM only",
    "num_only": "Num only",
}
PAIRS = [
    ("llm_then_num", "num_only"), ("num_then_llm", "num_only"), ("llm_only", "num_only"),
    ("llm_then_num", "llm_only"), ("num_then_llm", "llm_only"), ("llm_then_num", "num_then_llm"),
]
N = rc.N_EXAMPLES["test"]
SEEDS = tuple(range(8))


def intervals(deltas, draws=rc.DRAWS):
    """Use the identical seed and sentence draws as report_crossed.bootstrap."""
    n_pairs, n, size = deltas.shape
    assert (n, size) == (len(SEEDS), N)
    rng = np.random.default_rng([rc.SEED, *SEEDS])
    seed_weights = rc.multinomial_counts(rng, n, draws)
    rng = np.random.default_rng([rc.SEED, size])
    scores = np.empty((draws, n_pairs), dtype=float)
    values = deltas.reshape(-1, size).astype(np.float32)
    for start in range(0, draws, 512):
        batch = slice(start, min(start+512, draws))
        sentences = rc.multinomial_counts(rng, size, batch.stop-start)
        # One global sentence draw across all methods and seeds in a replicate.
        per_seed = (sentences @ values.T).reshape(-1, n_pairs, n)
        scores[batch] = (per_seed * seed_weights[batch, None, :]).sum(axis=-1)
    return 100 * np.quantile(scores / (n * size), [.025, .975], axis=0)


def analyze(df, matrices):
    rows, deltas = [], []
    for editor in ("Gemini", "Astra"):
        for rung in ("R3", "R4"):
            cohort = f"{rung}_{editor}".lower()
            prefix = f"{cohort}__k2__"
            g = df[(df.cohort == cohort) & (df.k == 2) & (df.split == "test")].sort_values("seed")
            if tuple(g.seed) != SEEDS or tuple(matrices[prefix + "seeds"]) != SEEDS:
                raise ValueError(f"Unpaired or missing seeds for {cohort}")
            saved, replay = {}, {}
            for m in METHODS:
                raw = N * g[m].to_numpy()
                saved[m] = np.rint(raw).astype(int)
                np.testing.assert_allclose(saved[m], raw, atol=1e-9, rtol=0)
                replay[m] = matrices[prefix + "test__" + m].astype(np.int8)
                # Only this historical one-count discrepancy is known. A
                # fresh replay matching the archive exactly is also valid.
                diff = replay[m].sum(axis=1) - saved[m]
                for seed in np.flatnonzero(diff):
                    if (cohort, m, seed, diff[seed]) != ("r3_gemini", "llm_then_num", 3, -1):
                        raise ValueError(f"Unexpected replay for {cohort}, {m}, seed {seed}")
            for left, right in PAIRS:
                net = saved[left] - saved[right]
                loo = (net.sum() - net) * 100 / ((len(net)-1) * N)
                replay_diff = replay[left] - replay[right]
                deltas.append(replay_diff)
                rows.append(dict(
                    editor=editor, rung=rung, split="exploratory test", editing_rounds=2,
                    first=METHODS[left], second=METHODS[right],
                    first_pct=100*saved[left].mean()/N, second_pct=100*saved[right].mean()/N,
                    first_minus_second_pp=100*net.mean()/N,
                    wins=(net > 0).sum(), ties=(net == 0).sum(), losses=(net < 0).sum(),
                    p_exact=sign_flip(net), loo_low_pp=loo.min(), loo_high_pp=loo.max(),
                    replay_pp=100*replay_diff.mean(), replay_p_exact=sign_flip(replay_diff.sum(axis=1)),
                    **{f"seed{s}_net_correct": net[s] for s in SEEDS}))
    table = pd.DataFrame(rows)
    table["holm_6"] = table.groupby(["editor", "rung"]).p_exact.transform(holm)
    table["holm_12"] = table.groupby("editor").p_exact.transform(holm)
    table["ci_low_pp"], table["ci_high_pp"] = intervals(np.stack(deltas))
    table["draws"], table["rng_seed"] = rc.DRAWS, rc.SEED
    return table


def main():
    df = pd.read_csv(rc.RESULTS / "report_analysis/per_seed.csv")
    with np.load(rc.PRED) as matrices:
        table = analyze(df, matrices)
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "test.csv", index=False, float_format="%.12g")
    print(table[["editor", "rung", "first", "second", "first_minus_second_pp",
                 "ci_low_pp", "ci_high_pp", "loo_low_pp", "loo_high_pp",
                 "wins", "p_exact", "holm_6", "holm_12"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
