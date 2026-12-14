"""Compare Gemini K=2 stopping rules on archived low-data curves, entirely offline.

Each arm selects checkpoints using development data only. Accuracy columns refer
to the reused test set. All comparisons are exploratory and conditional on a
single training pool. A selected step of zero retains the edited start.
"""
import csv
from itertools import product
import json
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results"
SOURCE = RESULTS / "ext_low_data/summary.json"
OUT = RESULTS / "report_stopping"
CONFIGS = {"R1": "logreg_neon_k2", "R2": "mlp_neon_pilot_k2",
           "R3": "deepmlp_neon_k2", "R4": "attn640_neon_k2"}
ARMS = {"hybrid128": ("128", "llm_then_num"), "num2048": ("2048", "num_only"),
        "hybrid2048": ("2048", "llm_then_num")}
CONTRASTS = {"low_vs_num": ("hybrid128", "num2048"), "low_vs_edited": ("hybrid128", "edited_only"),
             "full_vs_low": ("hybrid2048", "hybrid128")}
STEPS = [0, 50, 100, 200, 400, 600, 1000]
RULES = ("fixed_1000", "individual_dev_ce", "common_dev_ce")
N_TEST = 1821


def select(curves, rule):
    """Break CE ties by higher dev accuracy, then earlier checkpoint."""
    if rule == "fixed_1000":
        return [curve[-1] for curve in curves]
    if rule == "individual_dev_ce":
        return [min(curve, key=lambda p: (p["dev"]["ce"], -p["dev"]["acc"], p["step"]))
                for curve in curves]
    if rule == "common_dev_ce":
        return list(min(zip(*curves, strict=True), key=lambda points: (
            mean(p["dev"]["ce"] for p in points), -mean(p["dev"]["acc"] for p in points),
            points[0]["step"])))
    raise ValueError(rule)


def correct(point):
    count = point["test"]["acc"] * N_TEST
    if abs(count - round(count)) > 1e-8:
        raise ValueError("Expected integer test correct count")
    return round(count)


def sign_flip(differences):
    observed = abs(sum(differences))
    return mean(abs(sum(x * sign for x, sign in zip(differences, signs))) >= observed
                for signs in product((-1, 1), repeat=len(differences)))


def compute(archive):
    summary, details = [], []
    for rung, key in CONFIGS.items():
        cfg = archive["configs"][key]
        seeds = cfg["seeds"]
        assert len(set(seeds)) == len(seeds) and cfg["K"] == 2 and cfg["editor"].startswith("gemini-")
        curves = {}
        for arm, (size, method) in ARMS.items():
            data = cfg["per_N"][size]["per_seed"]
            curves[arm] = [data[str(s)][method]["curve"] for s in seeds]
            assert all([p["step"] for p in curve] == STEPS for curve in curves[arm])
        start = [curve[0] for curve in curves["hybrid128"]]
        assert start == [curve[0] for curve in curves["hybrid2048"]]
        for rule in RULES:
            chosen = {arm: select(curves[arm], rule) for arm in ARMS}
            counts = {arm: list(map(correct, points)) for arm, points in
                      {"edited_only": start, **chosen}.items()}
            row = dict(rung=rung, rule=rule, n=len(seeds))
            for arm, values in counts.items():
                row[arm+"_pct"] = 100 * mean(values) / N_TEST
            for arm, points in chosen.items():
                row[arm+"_step"] = points[0]["step"] if rule != "individual_dev_ce" else None
            for label, (left, right) in CONTRASTS.items():
                diff = [a - b for a, b in zip(counts[left], counts[right])]
                row[label+"_pp"] = 100 * mean(diff) / N_TEST
                row[label+"_wins"] = sum(d > 0 for d in diff)
                row[label+"_ties"] = diff.count(0)
                row[label+"_losses"] = sum(d < 0 for d in diff)
                # A shared checkpoint depends on the other seeds' development curves.
                row[label+"_p_raw"] = None if rule == "common_dev_ce" else sign_flip(diff)
            summary.append(row)
            for i, seed in enumerate(seeds):
                details.append(dict(rung=rung, rule=rule, seed=seed,
                                    **{arm+"_pct": 100*v[i]/N_TEST for arm, v in counts.items()},
                                    **{arm+"_step": points[i]["step"] for arm, points in chosen.items()}))
    return summary, details


def main():
    summary, details = compute(json.loads(SOURCE.read_text()))
    OUT.mkdir(exist_ok=True)
    for name, rows in [("summary", summary), ("per_seed", details)]:
        with (OUT / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"{name}.csv: {len(rows)} rows")


if __name__ == "__main__":
    main()
