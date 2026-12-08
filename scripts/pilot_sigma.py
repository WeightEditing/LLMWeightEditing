"""Pilot: select the random sparse-perturbation scale sigma on DEV.

Control applied post-training (from N_G(theta_0)) with the same candidate budget as the main
study's editing (K_main candidates) and the same acceptance rule (feedback CE must decrease).
Pilot seeds only. Rule: highest mean dev accuracy; ties (<0.002) -> lower mean dev CE.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data  # noqa: E402
from src.controls import random_sparse_search  # noqa: E402
from src.model import init_params, metrics, train_adamw  # noqa: E402

P = json.load(open(ROOT / "protocol.json"))
d = data.load()
fb = d["feedback_idx"]
Xf, yf = d["X_pool"][fb], d["y_pool"][fb]
rows = []
for sigma in P["perturbation"]["sigma_grid"]:
    res = []
    for s in P["pilot"]["seeds"]:
        ng, _ = train_adamw(init_params(s), d["X_pool"], d["y_pool"], P["G"], P["lr"], P["wd"], s)
        q, log = random_sparse_search(ng, Xf, yf, P["main"]["K"], sigma, s, P["perturbation"]["frac"])
        m0, m = metrics(ng, d["X_dev"], d["y_dev"]), metrics(q, d["X_dev"], d["y_dev"])
        res.append({"seed": s, "dev_before": m0, "dev_after": m, "accepted": sum(r["accepted"] for r in log)})
    row = {"sigma": sigma, "per_seed": res,
           "dev_acc": float(np.mean([r["dev_after"]["acc"] for r in res])),
           "dev_ce": float(np.mean([r["dev_after"]["ce"] for r in res])),
           "dev_acc_delta": float(np.mean([r["dev_after"]["acc"] - r["dev_before"]["acc"] for r in res])),
           "accepted": float(np.mean([r["accepted"] for r in res]))}
    rows.append(row)
    print(f"sigma={sigma}: dev acc {row['dev_acc']:.4f} (delta {row['dev_acc_delta']:+.4f}) "
          f"ce {row['dev_ce']:.4f} accepted {row['accepted']:.1f}/{P['main']['K']}")
best = max(rows, key=lambda r: r["dev_acc"])
tied = [r for r in rows if best["dev_acc"] - r["dev_acc"] < 0.002]
chosen = min(tied, key=lambda r: r["dev_ce"])["sigma"]
print("chosen sigma:", chosen)
(ROOT / "results" / "pilot").mkdir(parents=True, exist_ok=True)
json.dump({"grid": rows, "chosen_sigma": chosen}, open(ROOT / "results/pilot/sigma_sweep.json", "w"), indent=1)
