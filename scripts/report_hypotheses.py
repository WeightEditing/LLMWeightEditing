"""Offline tests of the original R2 hypotheses (Claude, ten editing rounds).

The evaluated checkpoints belong to the frozen study. Contrasts here, including
the integration windows and rate comparisons, are supplemental analyses. Each
seed contributes once to each paired test. Values are percentage points except
where a count, probability, step, multiplier, or duration is explicit. Tests are
two-sided and unadjusted. The intervals condition on the fixed examples.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data  # noqa: E402
from src.model import evaluate, train_adamw  # noqa: E402

MAIN = ROOT / "results/main"
OUT = ROOT / "results/report_inference"
SEEDS = list(range(5))
STEPS = [0, 10, 25, 50, 100, 150, 200, 300, 400, 500, 750, 1000]
RATES = [1.0, 0.1, 0.01]


def weights(path):
    with np.load(path) as p:
        return dict(p)


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def paired(hypothesis, split, contrast, x):
    """Exact, two-sided seed sign flips using the absolute paired mean statistic."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n != len(SEEDS) or not np.isfinite(x).all():
        raise ValueError("A contrast must contain one finite observation per seed")
    signs = np.array(list(itertools.product((-1, 1), repeat=n)))
    # Tolerate floating roundoff in sums with tied or zero differences.
    p = np.mean(np.abs(signs @ x) >= abs(x.sum()) - 1e-10)
    sd = x.std(ddof=1)
    half = t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    dropped = (x.sum() - x) / (n - 1)
    return dict(hypothesis=hypothesis, split=split, contrast=contrast, n=n,
                mean_pp=x.mean(), sd_pp=sd, t95_low_pp=x.mean()-half, t95_high_pp=x.mean()+half,
                p_exact=p, positive=(x > 1e-10).sum(), negative=(x < -1e-10).sum(),
                zero=(np.abs(x) <= 1e-10).sum(), leave_one_out_min_pp=dropped.min(),
                leave_one_out_max_pp=dropped.max(), **{f"seed{s}_pp": v for s, v in enumerate(x)})


def reconstruct(protocol, study):
    """Re-evaluate stored classifiers and replay numerical learning curves on CPU."""
    d = data.load(include_test=True)
    fb = d["feedback_idx"]
    splits = {"dev": (d["X_dev"], d["y_dev"]), "test": (d["X_test"], d["y_test"]),
              "feedback": (d["X_pool"][fb], d["y_pool"][fb])}
    check([len(y) for _, y in splits.values()], [872, 1821, 128])
    curves, repairs, rates = [], [], []
    for seed in SEEDS:
        path = MAIN / f"seed{seed}"
        stored = study["per_seed"][str(seed)]
        theta = weights(path / "theta0.npz")
        edited = weights(path / "llm_from_init/round10_params.npz")
        num = weights(path / "num_only.npz")
        post = weights(path / "llm_after_num/round10_params.npz")
        for phase in ("llm_after_num", "llm_from_init"):
            for k in range(1, 11):
                r = json.loads((path / phase / f"round{k:02d}.json").read_text())
                if r["round"] != k or r["editor_model"] != protocol["editor"]["model"]:
                    raise ValueError(f"Unexpected editor or round at {seed}, {phase}, {k}")

        for split, (X, y) in splits.items():
            a, b = (evaluate(p, X, y)["pred"] == y for p in (num, post))
            fixed, broken = int((~a & b).sum()), int((a & ~b).sum())
            archived = stored["flips"][split]["num_only->num_then_llm"]
            check([fixed, broken, len(y)], [archived["corrected"], archived["introduced"], archived["n"]])
            check([a.mean(), b.mean()], [stored["metrics"][split][c]["acc"]
                                         for c in ("num_only", "num_then_llm")])
            repairs.append(dict(seed=seed, split=split, n_examples=len(y), corrected=fixed,
                                introduced=broken, net=fixed-broken, change_pp=100*(fixed-broken)/len(y)))

        def train(p, multiplier):
            return train_adamw(p, d["X_pool"], d["y_pool"], protocol["G"],
                               protocol["lr"]*multiplier, protocol["wd"], seed,
                               batch_size=protocol["batch_size"], arch="mlp",
                               eval_steps=STEPS, eval_fn=lambda q: evaluate(q, *splits["dev"])["acc"])

        _, baseline = train(theta, 1.)
        correct = evaluate(edited, *splits["test"])["pred"] == d["y_test"]
        check(correct.mean(), stored["metrics"]["test"]["llm_only"]["acc"])
        for rate in RATES:
            trained, log = train(edited, rate)
            key = f"x{rate:g}"
            after = evaluate(trained, *splits["test"])["pred"] == d["y_test"]
            retention = after[correct].mean()
            check([after.mean(), retention, correct.sum()],
                  [stored["metrics"]["test"]["llm_then_num_"+key]["acc"],
                   stored["retention"]["test"][key]["retained"],
                   stored["retention"]["test"][key]["n_src_correct"]])
            rates.append(dict(seed=seed, lr_multiplier=rate, lr=protocol["lr"]*rate,
                              test_acc_pct=100*after.mean(), retention_pct=100*retention,
                              initially_correct=correct.sum(), initially_wrong=(~correct).sum(),
                              corrected=(~correct & after).sum(), introduced=(correct & ~after).sum(),
                              gain_vs_edited_pp=100*(after.mean()-correct.mean())))
            if rate != 1:
                continue
            for arm, replay in [("llm_then_num", log), ("num_only", baseline)]:
                check([g for g, _ in replay["curve"]], STEPS)
                check(replay["curve"], [(g, m["acc"]) for g, m in stored["curves"][arm]])
            for (step, init_acc), (_, num_acc) in zip(log["curve"], baseline["curve"]):
                curves.append(dict(seed=seed, step=step, init_acc_pct=100*init_acc, num_acc_pct=100*num_acc,
                                   advantage_pp=100*(init_acc-num_acc)))
    return pd.DataFrame(curves), pd.DataFrame(repairs), pd.DataFrame(rates)


def main():
    protocol = json.loads((ROOT / "protocol.json").read_text())
    if not protocol["status"].startswith("FROZEN"):
        raise ValueError("Test evaluation requires a frozen protocol")
    study = json.loads((MAIN / "summary_with_test.json").read_text())
    if not (study["test_evaluated"] and study["phase"] == "main"
            and protocol["main"] == {"K": 10, "seeds": SEEDS}
            and study["K"] == 10 and study["seeds"] == SEEDS
            and protocol["lr_continuation_multipliers"] == RATES
            and protocol["editor"]["model"] == "claude-opus-5-5"
            and study["G"] == 1000 and all(protocol[k] == study[k] for k in ("lr", "wd", "G"))):
        raise ValueError("Unexpected frozen study settings")
    curves, repairs, rates = reconstruct(protocol, study)
    gap = curves.pivot(index="seed", columns="step", values="advantage_pp").loc[SEEDS, STEPS]
    tests = [paired("H1", "dev", f"init_minus_num_step{g}", gap[g]) for g in (0, 100, 1000)]
    tests.append(paired("H1", "dev", "change_in_gap_0_to_100", gap[100]-gap[0]))
    tests.append(paired("H1", "dev", "change_in_gap_100_to_1000", gap[1000]-gap[100]))
    # Linear interpolation at the archived steps. Dividing by width gives an
    # average gap in pp without overweighting densely sampled early checkpoints.
    for lo, hi in [(0, 100), (100, 1000), (0, 1000)]:
        window = gap.loc[:, lo:hi]
        integral = np.trapezoid(window.to_numpy(), x=window.columns.to_numpy(), axis=1)
        tests.append(paired("H1", "dev", f"integrated_gap_{lo}_to_{hi}", integral/(hi-lo)))
    for split in ("test", "dev", "feedback"):
        change = repairs[repairs.split == split].set_index("seed").loc[SEEDS, "change_pp"]
        tests.append(paired("H2", split, "post_minus_num", change))
    for metric in ("retention_pct", "test_acc_pct"):
        dose = rates.pivot(index="seed", columns="lr_multiplier", values=metric).loc[SEEDS]
        for low, high in ((0.01, 1.), (0.1, 1.), (0.01, 0.1)):
            tests.append(paired("H3", "test", f"{metric}_{low:g}x_minus_{high:g}x", dose[low]-dose[high]))
    summary = pd.DataFrame(tests)
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, frame in [("", summary), ("_curves", curves), ("_repairs", repairs), ("_rates", rates)]:
        frame.to_csv(OUT / f"hypotheses{suffix}.csv", index=False, float_format="%.12g")
    print(summary.iloc[:, :12].round(4).to_string(index=False))
    print(rates.groupby("lr_multiplier").mean().round(4).to_string())


if __name__ == "__main__":
    main()
