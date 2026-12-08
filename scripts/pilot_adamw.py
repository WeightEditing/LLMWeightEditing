"""Pilot: AdamW lr x weight-decay grid on DEV (proposal Sec. 5 'Update protocol').

Grid lr in {3e-4, 1e-3, 3e-3}, wd in {0, 0.01}; pilot seeds 100-102 (disjoint from main seeds).
Runs to 4,000 steps, logging dev metrics along the way, to check convergence at G=1,000
before fixing the budget.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data  # noqa: E402
from src.model import init_params, metrics, train_adamw  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "pilot"
OUT.mkdir(parents=True, exist_ok=True)
d = data.load()
SEEDS = [100, 101, 102]
STEPS = [0, 50, 100, 250, 500, 750, 1000, 1500, 2000, 3000, 4000]
rows = []
for lr, wd in itertools.product([3e-4, 1e-3, 3e-3], [0.0, 0.01]):
    curves = []
    for s in SEEDS:
        _, log = train_adamw(init_params(s), d["X_pool"], d["y_pool"], max(STEPS), lr, wd, s,
                             eval_fn=lambda p: metrics(p, d["X_dev"], d["y_dev"]), eval_steps=STEPS)
        curves.append({st: m for st, m in log["curve"]})
    mean = {st: {k: float(np.mean([c[st][k] for c in curves])) for k in ("acc", "f1", "ce")}
            for st in STEPS}
    rows.append({"lr": lr, "wd": wd, "dev_mean_by_step": mean})
    print(f"lr={lr:g} wd={wd}: " + "  ".join(
        f"{st}:{mean[st]['acc']:.3f}/{mean[st]['ce']:.3f}" for st in STEPS))

json.dump({"seeds": SEEDS, "steps": STEPS, "grid": rows}, open(OUT / "adamw_sweep.json", "w"), indent=1)
