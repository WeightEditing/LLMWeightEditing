"""Score the three LLM conditions from completed R3/R4 edits, without API calls."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean, stdev

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze import CURVE_STEPS, P  # noqa: E402
from scripts.ext_random_baselines import prepare_datasets  # noqa: E402
from src import data  # noqa: E402
from src.model import metrics, train_adamw  # noqa: E402


def _aggregate(records: list[dict]) -> dict:
    """Take the mean and sample SD at each numeric leaf over the same seeds."""
    out = {}
    for key, value in records[0].items():
        values = [r[key] for r in records]
        if isinstance(value, dict):
            out[key] = _aggregate(values)
        else:
            out[key] = {"mean": mean(values), "sd": stdev(values) if len(values) > 1 else None}
    return out


def compare_gemini(folders: list[Path], output: Path) -> None:
    """Pair accuracy with the archived Gemini results at the same seed and edit count."""
    reference = json.loads((ROOT / "results/ext_trajectories/summary.json").read_text())
    by_name = {r["name"]: r for r in reference["runs"]}
    rows = []
    seeds = None
    for folder in folders:
        run = json.loads((folder / "summary_with_test.json").read_text())
        gemini = by_name[run["starting_checkpoints"]]
        if seeds is None:
            seeds = run["seeds"]
        if run["seeds"] != seeds or not set(seeds).issubset(gemini["seeds"]):
            raise ValueError(f"Missing paired seeds in {folder}")
        if any(run[key] != value for key, value in gemini["hparams"].items()):
            raise ValueError(f"Different training parameters in {folder}")
        for k, conditions in run["aggregate"].items():
            for condition in conditions:
                for split in ("dev", "test", "feedback"):
                    a, g = ([r["per_seed"][str(s)]["iso_rounds"][k][condition][split]["acc"]
                             for s in seeds] for r in (run, gemini))
                    diff = [100 * (x - y) for x, y in zip(a, g)]
                    rows.append([run["arch"], k, condition, "test*" if split == "test" else split,
                                 mean(a), stdev(a), mean(g), stdev(g), mean(diff), stdev(diff), *a, *g])
    with output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["arch", "K", "condition", "split", "astra_mean_acc", "astra_sd",
                         "gemini_archived_mean_acc", "gemini_archived_sd", "astra_minus_gemini_pp",
                         "paired_sd_pp", *[f"{m}_acc_seed{s}" for m in ("astra", "gemini") for s in seeds]])
        writer.writerows(rows)


def analyze(folder: Path) -> dict:
    cfg = json.loads((folder / "config.json").read_text())
    arch, seeds = cfg["arch"], cfg["seeds"]
    if not P["status"].startswith("FROZEN"):
        raise RuntimeError("Test evaluation requires a frozen protocol")
    if not seeds or len(set(seeds)) != len(seeds) or not 0 < cfg["k_post"] <= cfg["k_init"]:
        raise ValueError(f"Invalid seeds or edit budgets in {folder}/config.json")

    # An interrupted edit must never appear as a completed smaller experiment.
    for seed in seeds:
        for name, budget in (("llm_from_init", cfg["k_init"]), ("llm_after_num", cfg["k_post"])):
            for k in range(1, budget + 1):
                base = folder / f"seed{seed}" / name
                for suffix in (".json", "_params.npz"):
                    path = base / f"round{k:02d}{suffix}"
                    if not path.is_file():
                        raise FileNotFoundError(path)

    ds = prepare_datasets(data.load(include_test=True))[arch]

    def dev(params):
        return metrics(params, ds["Xd"], ds["yd"], M=ds["Md"], arch=arch)

    def score(params):
        return {
            "feedback": metrics(params, ds["Xfb"], ds["yfb"], M=ds["Mfb"], arch=arch),
            "dev": dev(params),
            "test": metrics(params, ds["Xt"], ds["yt"], M=ds["Mt"], arch=arch),
        }

    per_seed = {}
    for seed in seeds:
        sd = folder / f"seed{seed}"
        out = sd / "llm_then_num"
        out.mkdir(exist_ok=True)
        rounds, curves = {}, {}
        for k in range(1, cfg["k_init"] + 1):
            filename = f"round{k:02d}_params.npz"
            with np.load(sd / "llm_from_init" / filename) as saved:
                edited = dict(saved)
            # Reuse T_k for LLM only and LLM -> Num, with fresh AdamW state at each k.
            trained, log = train_adamw(
                edited, ds["Xp"], ds["yp"], cfg["G"], cfg["lr"], cfg["wd"], seed,
                batch_size=cfg["batch_size"], M=ds["Mp"], arch=arch,
                eval_fn=dev, eval_steps=[*CURVE_STEPS, cfg["G"]],
            )
            np.savez(out / filename, **trained)
            curves[str(k)] = {str(step): values for step, values in log["curve"]}
            row = {"llm_only": score(edited), "llm_then_num": score(trained)}
            if k <= cfg["k_post"]:
                with np.load(sd / "llm_after_num" / filename) as saved:
                    row["num_then_llm"] = score(dict(saved))
            rounds[str(k)] = row
        per_seed[str(seed)] = {"iso_rounds": rounds, "llm_then_num_dev_curves": curves}

    stats = _aggregate(list(per_seed.values()))
    aggregate = stats["iso_rounds"]
    summary = {
        **cfg, "k_matched": cfg["k_post"], "test_exploratory": True, "per_seed": per_seed,
        "aggregate": aggregate, "llm_then_num_dev_curves": stats["llm_then_num_dev_curves"],
    }
    (folder / "summary_with_test.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["arch", "n", "K", "condition", "split", "acc_mean", "acc_sd",
                         "macro_f1_mean", "macro_f1_sd", "ce_mean", "ce_sd"])
        for k, conditions in aggregate.items():
            for name, scores in conditions.items():
                for split, row in scores.items():
                    label = "test*" if split == "test" else split
                    writer.writerow([arch, len(seeds), k, name, label,
                                     *(row[m][s] for m in ("acc", "f1", "ce") for s in ("mean", "sd"))])
    matched = aggregate[str(cfg["k_post"])]
    print(f"{arch} K={cfg['k_post']} mean dev/test* accuracy  " + "  ".join(
        f"{name}={row['dev']['acc']['mean']:.4f}/{row['test']['acc']['mean']:.4f}"
        for name, row in matched.items()), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="+")
    for target in parser.parse_args().folder:
        analyze(target)
