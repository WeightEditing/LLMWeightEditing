"""Rebuild the paired paper tables with `python scripts/report_analysis.py` (CPU only).

Accuracy and differences are proportions. Positive init_minus_post favors editing
before training. K denotes a prefix of a recorded trajectory, not a new prompt
with a shorter horizon. Only Claude main at K=10 was frozen. The other slices,
including Claude's K=2 and K=3 prefixes, are exploratory.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.ext_random_baselines import prepare_datasets, run_adamw_eval  # noqa: E402
from src import data  # noqa: E402
from src.model import ARCH_HPARAMS, evaluate, metrics  # noqa: E402

RESULTS = ROOT / "results"
OUT = RESULTS / "report_analysis"
COHORTS = {
    "r1_gemini": "ext_scale_logreg_gemini-4-neon",
    "r2_claude": "main",
    "r2_gemini": "pilot_gemini-4-neon",
    "r3_gemini": "ext_scale_deepmlp_gemini-4-neon",
    "r3_astra": "ext_scale_deepmlp_gpt-6.2-astra_n8",
    "r4_gemini": "ext_scale_attn640_gemini-4-neon",
    "r4_astra": "ext_scale_attn640_gpt-6.2-astra_n8",
}
KEYS = ["cohort", "arch", "editor", "k", "split"]
N_EXAMPLES = {"dev": 872, "test": 1821}
DIFFS = {
    "init_minus_num": ("llm_then_num", "num_only"),
    "post_minus_num": ("num_then_llm", "num_only"),
    "init_minus_post": ("llm_then_num", "num_then_llm"),
    "step100_gain": ("init_step100", "num_step100"),
    "training_after_edit": ("llm_then_num", "llm_only"),
}


def read(path):
    return json.loads(path.read_text())


def weights(path):
    with np.load(path) as arrays:
        return dict(arrays)


def check_pair(folder, ref):
    """The two editors must see the same initial parameters and first prompts."""
    for name in ("theta0.npz", "num_only.npz", "llm_from_init/round01_prompt.txt",
                 "llm_after_num/round01_prompt.txt"):
        if (folder / name).read_bytes() != (ref / name).read_bytes():
            raise ValueError(f"Unpaired start in {folder / name}")


def collect():
    if not read(ROOT / "protocol.json")["status"].startswith("FROZEN"):
        raise ValueError("Test evaluation requires the frozen study protocol")
    datasets = prepare_datasets(data.load(include_test=True))
    archive = {run["name"]: run for run in read(RESULTS / "ext_trajectories/summary.json")["runs"]}
    rows, audit, baselines = [], [], {}
    for cohort, name in COHORTS.items():
        editor = cohort.split("_")[1].title()
        folder = RESULTS / name
        astra = editor == "Astra"
        source = read(folder / "summary_with_test.json") if astra else archive[name]
        # Astra reuses the original Gemini Num starts, including platform rounding.
        ref = archive[source["starting_checkpoints"]] if astra else source
        arch, seeds = ref["arch"], ref["seeds"]
        expected = range(100, 103) if cohort == "r2_gemini" else range(8 if arch in ("deepmlp", "attn640") else 5)
        if seeds != list(expected) or seeds != source["seeds"] or source["arch"] != arch:
            raise ValueError(f"Unexpected cohort in {folder}")
        cfg = read(folder / "config.json") if name != "main" else read(ROOT / "protocol.json")
        if ref["hparams"] != ARCH_HPARAMS[arch] or any(cfg[key] != val for key, val in ref["hparams"].items()):
            raise ValueError(f"Unmatched optimizer in {folder}")
        if cfg.get("tools") or cfg.get("mask_names"):
            raise ValueError(f"Expected no tools or masking in {folder}")
        ds = datasets[arch]
        print(f"{cohort}  {arch}  n={len(seeds)}", flush=True)
        for seed in seeds:
            sd = folder / f"seed{seed}"
            if astra:
                check_pair(sd, RESULTS / ref["name"] / sd.name)
            saved = source["per_seed"][str(seed)]
            base = ref["per_seed"][str(seed)]
            if (arch, seed) not in baselines:
                baselines[arch, seed] = run_adamw_eval(weights(sd / "theta0.npz"), ds, arch, seed)
            num = baselines[arch, seed]
            ng = weights(sd / "num_only.npz")
            for k in ([2, 3, 10] if name == "main" else [2, 3]):
                src = saved["iso_rounds"][str(k)]
                ckpt = f"round{k:02d}_params.npz"
                llm = weights(sd / "llm_from_init" / ckpt)
                post = weights(sd / "llm_after_num" / ckpt) if k <= base["K_post"] else None
                init = run_adamw_eval(llm, ds, arch, seed)
                for split, size in N_EXAMPLES.items():
                    x, y, mask = (ds[key + split[0]] for key in ("X", "y", "M"))
                    if len(y) != size:
                        raise ValueError(f"Unexpected {split} size")
                    # Preserve the original final accuracies. Audit the local CPU
                    # replay separately and use it for both step-100 starts.
                    row = dict(cohort=cohort, arch=arch, editor=editor, k=k, split=split, seed=seed,
                               num_only=base["r0_post"][split]["acc"],
                               llm_only=src["llm_only"][split]["acc"],
                               llm_then_num=src["llm_then_num"][split]["acc"],
                               num_then_llm=src["num_then_llm"][split]["acc"] if post else None,
                               num_step100=num["step100_dev_acc"] if split == "dev" else None,
                               init_step100=init["step100_dev_acc"] if split == "dev" else None)
                    rows.append(row)
                    local = {"num_only": num[split + "_acc"], "llm_then_num": init[split + "_acc"]}
                    for cond, params in (("num_checkpoint", ng), ("llm_only", llm), ("num_then_llm", post)):
                        if params is not None:
                            local[cond] = metrics(params, x, y, M=mask, arch=arch)["acc"]
                    for cond, value in local.items():
                        recorded = row["num_only" if cond == "num_checkpoint" else cond]
                        audit.append({**{key: row[key] for key in KEYS}, "seed": seed,
                                      "condition": cond, "archive": recorded, "replay": value,
                                      "delta_correct": round((value - recorded) * size)})
    df = pd.DataFrame(rows)
    for name, (left, right) in DIFFS.items():
        df[name] = df[left] - df[right]
    return df, pd.DataFrame(audit)


def paired(values, split):
    """Unadjusted 95% t interval and two-sided seed sign flips, including ties.

    Integer changes in correct counts prevent roundoff from breaking ties.
    The interval and test characterize variability over paired seeds, conditional
    on the fixed split. Sign flips assume exchangeability under the null.
    """
    n, size = len(values), N_EXAMPLES[split]
    changes = np.rint(values.to_numpy() * size).astype(int)
    if not np.allclose(values, changes / size, rtol=0, atol=1e-12):
        raise ValueError("Expected integral differences in correct predictions")
    signs = np.array(list(itertools.product((-1, 1), repeat=n)))
    p = np.mean(np.abs(signs @ changes) >= abs(changes.sum()))
    avg, sd = changes.mean() / size, changes.std(ddof=1) / size
    half = t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return dict(n=n, mean=avg, sd=sd, ci_low=avg-half, ci_high=avg+half, p=p,
                wins=(changes > 0).sum(), ties=(changes == 0).sum(), losses=(changes < 0).sum())


def contrasts(df, keys, columns):
    rows = []
    for key, group in df.groupby(keys, sort=False):
        ident = dict(zip(keys, key))
        for col in columns:
            if group[col].isna().all():
                continue
            if group[col].isna().any() or group.seed.duplicated().any():
                raise ValueError(f"Incomplete or duplicate pairs for {ident}, {col}")
            rows.append({**ident, "contrast": col, **paired(group[col], ident["split"])})
    return pd.DataFrame(rows)


def summarize(df):
    groups = df.groupby(KEYS, sort=False)
    metrics_cols = df.columns.drop(KEYS + ["seed"])
    means = pd.concat([groups.size().rename("n"), groups[metrics_cols].mean(),
                       groups[metrics_cols].std(ddof=1).add_suffix("_sd")], axis=1).reset_index()
    tests = contrasts(df, KEYS, DIFFS)
    # Only the seven matched dev order comparisons are in this Holm family.
    order = tests[(tests.k == 2) & (tests.split == "dev") &
                  (tests.contrast == "init_minus_post")].sort_values("p")
    if set(order.cohort) != set(COHORTS) or len(order) != 7:
        raise ValueError("Expected all seven order tests")
    tests.loc[order.index, "p_holm"] = (order.p * np.arange(7, 0, -1)).cummax().clip(upper=1)

    # Compare only the two architecture pairs with common seeds, optimizer,
    # starting weights and prompts. R2 uses disjoint main and pilot seeds.
    keys = ["arch", "k", "split", "seed"]
    subset = df[df.arch.isin(["deepmlp", "attn640"])].set_index(keys)
    differences = subset.loc[subset.editor == "Astra", metrics_cols].subtract(
        subset.loc[subset.editor == "Gemini", metrics_cols])
    if len(differences) != 64 or not (differences.num_only == 0).all():
        raise ValueError("Expected identical numerical starts for Astra and Gemini")
    editor_tests = contrasts(differences.reset_index(), keys[:-1],
                             ["llm_only", "llm_then_num", "num_then_llm", "init_step100",
                              "init_minus_post", "training_after_edit"])
    editor_tests.insert(1, "comparison", "Astra minus Gemini")
    return means, tests, editor_tests


def frozen_bootstrap():
    """Paired percentile intervals on Claude's frozen K=10 test comparison.

    Sentences are shared across all seed rows. A draw selects a multiset of
    columns and, independently, a multiset of rows. Their Cartesian product
    is used for both contrasts. The fixed-seed variant reuses the columns.
    """
    main = RESULTS / "main"
    report = read(main / "summary_with_test.json")
    orig = next(r for r in read(RESULTS / "ext_trajectories/summary.json")["runs"]
                if r["name"] == "main")["per_seed"]
    ds = prepare_datasets(data.load(include_test=True))["mlp"]
    n_seeds, n_test = len(report["seeds"]), len(ds["yt"])
    if (report["K"], n_seeds, n_test) != (10, 5, 1821) or not report["test_evaluated"]:
        raise ValueError("Expected the frozen five-seed Claude experiment")

    deltas = []
    for seed in report["seeds"]:
        sd = main / f"seed{seed}"
        start = weights(sd / "llm_from_init/round10_params.npz")
        arms = {"llm_then_num": run_adamw_eval(start, ds, "mlp", seed)["params"],
                "num_then_llm": weights(sd / "llm_after_num/round10_params.npz"),
                "num_only": weights(sd / "num_only.npz")}
        correct = {}
        saved = report["per_seed"][str(seed)]
        for name, params in arms.items():
            pred = evaluate(params, ds["Xt"], ds["yt"], arch="mlp")["pred"]
            correct[name] = (pred == ds["yt"]).astype(np.int8)
            if correct[name].mean() != saved["metrics"]["test"][name]["acc"]:
                raise ValueError(f"Accuracy drift for {name}, seed {seed}")
        init, post, num = (correct[name] for name in ("llm_then_num", "num_then_llm", "num_only"))
        # Check the available paired discordances as well as the marginal scores.
        mc = orig[str(seed)]["mcnemar"]["test"]
        flips = saved["flips"]["test"]["num_only->num_then_llm"]
        if ((sum_counts(init - num) != (mc["c"], mc["b"])) or
                (sum_counts(post - num) != (flips["corrected"], flips["introduced"]))):
            raise ValueError(f"Paired prediction drift for seed {seed}")
        deltas.append(np.stack([init - post, init - num], axis=-1))

    delta = np.stack(deltas)  # seed × sentence × contrast, in {-1, 0, 1}
    draws, rng_seed, block = 10_000, 20261214, 100
    rng = np.random.default_rng(rng_seed)
    row_ids = rng.integers(n_seeds, size=(draws, n_seeds))
    crossed, fixed = np.empty((draws, 2)), np.empty((draws, 2))
    summed = delta.sum(axis=0)
    for first in range(0, draws, block):
        batch = slice(first, first + block)
        col_ids = rng.integers(n_test, size=(block, n_test))
        sampled = delta[row_ids[batch, :, None], col_ids[:, None, :]]
        crossed[batch] = sampled.mean(axis=(1, 2))
        fixed[batch] = summed[col_ids].mean(axis=1) / n_seeds
    rows = []
    for label, samples in (("seeds_and_sentences", crossed), ("sentences_only", fixed)):
        for col, contrast in enumerate(("init_minus_post", "init_minus_num")):
            lo, hi = np.quantile(samples[:, col], [0.025, 0.975])
            rows.append(dict(cohort="r2_claude", k=10, split="test", contrast=contrast,
                             resample=label, mean=delta[:, :, col].mean(), ci_low=lo, ci_high=hi,
                             draws=draws, rng_seed=rng_seed, n_seeds=n_seeds, n_sentences=n_test))
    return pd.DataFrame(rows)


def sum_counts(difference):
    return (difference > 0).sum(), (difference < 0).sum()


def main():
    df, audit = collect()
    means, tests, editors = summarize(df)
    OUT.mkdir(exist_ok=True)
    for name, frame in [("per_seed", df), ("means", means), ("contrasts", tests),
                        ("editors", editors), ("replay", audit), ("bootstrap", frozen_bootstrap())]:
        frame.to_csv(OUT / f"{name}.csv", index=False)
    print(tests[(tests.k == 2) & (tests.split == "dev") &
                (tests.contrast == "init_minus_post")].to_string(index=False))
    print(f"Archive vs replay differences in correct counts: {(audit.delta_correct != 0).sum()} rows")


if __name__ == "__main__":
    main()
