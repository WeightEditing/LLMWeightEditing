"""50-seed comparison and feature-permutation controls for Astra R3 & R4 ($0 CPU, parallel)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import torch
torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.ext_random_baselines import (  # noqa: E402
    N_PERMS_PER_SEED,
    PERM_RNG_OFFSET,
    RAND_SEEDS,
    mean_sd,
    permute_checkpoint,
    prepare_datasets,
    run_adamw_eval,
)
from src import data  # noqa: E402
from src.model import evaluate  # noqa: E402

RESULTS = ROOT / "results"
OUT_DIR = RESULTS / "ext_random_baselines"

SPECS = [
    ("deepmlp_astra_k2", "deepmlp", "results/ext_scale_deepmlp_gpt-6.2-astra_n8", list(range(8)), 2),
    ("attn640_astra_k2", "attn640", "results/ext_scale_attn640_gpt-6.2-astra_n8", list(range(8)), 2),
    ("attn640_astra_k3", "attn640", "results/ext_scale_attn640_gpt-6.2-astra_n8", list(range(8)), 3),
]

_DS = None


def _init_worker(ds_all):
    global _DS
    torch.set_num_threads(1)
    _DS = ds_all


def _run_seed(task: tuple[str, str, str, int, int]) -> tuple[str, int, dict]:
    rid, arch, folder, s, K = task
    ds = _DS[arch]
    sd = ROOT / folder / f"seed{s}"
    tk = dict(np.load(sd / "llm_from_init" / f"round{K:02d}_params.npz"))

    kw_d = {"M": ds["Md"], "arch": arch} if arch == "attn640" else {"arch": arch}
    kw_t = {"M": ds["Mt"], "arch": arch} if arch == "attn640" else {"arch": arch}
    ev_ed_d = evaluate(tk, ds["Xd"], ds["yd"], **kw_d)
    ev_ed_t = evaluate(tk, ds["Xt"], ds["yt"], **kw_t)
    l2n_res = run_adamw_eval(tk, ds, arch, s)

    perm_runs = []
    for p_idx in range(N_PERMS_PER_SEED):
        rng = np.random.default_rng(PERM_RNG_OFFSET + s * 100 + p_idx)
        tk_perm = permute_checkpoint(tk, arch, rng, vocab=ds.get("vocab"))
        pres = run_adamw_eval(tk_perm, ds, arch, s)
        perm_runs.append({k: v for k, v in pres.items() if k != "params"})

    perm_mean = {
        m: float(np.mean([pr[m] for pr in perm_runs]))
        for m in ("step100_dev_acc", "dev_acc", "test_acc", "dev_ce", "test_ce", "fb_ce")
    }
    return rid, s, {
        "llm_only": {"dev_acc": float(ev_ed_d["acc"]), "test_acc": float(ev_ed_t["acc"])},
        "llm_then_num": {k: v for k, v in l2n_res.items() if k != "params"},
        "perm_runs": perm_runs,
        "perm_mean": perm_mean,
    }


def main():
    t0 = time.perf_counter()
    base = json.loads((OUT_DIR / "summary.json").read_text())
    rand_dist = base["random_50_seeds"]
    d = data.load(include_test=True)
    ds_all = prepare_datasets(d)

    tasks = []
    for rid, arch, folder, seeds, K in SPECS:
        for s in seeds:
            tasks.append((rid, arch, folder, s, K))

    n_workers = min(10, os.cpu_count() or 8)
    print(f"Running {len(tasks)} Astra seed tasks ({len(tasks)*5} perms + L2N) across {n_workers} workers...")
    grouped: dict[str, dict[int, dict]] = {rid: {} for rid, *_ in SPECS}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(ds_all,)) as ex:
        for fut in as_completed([ex.submit(_run_seed, t) for t in tasks]):
            rid, s, res = fut.result()
            grouped[rid][s] = res

    out = {"wall_s": time.perf_counter() - t0, "rungs": {}}
    lines = ["# Astra R3 & R4 50-Seed & Permutation Controls (`$0` CPU)", ""]
    lines.append("| Rung | Edit first Dev | Dev pct (n/50) | Dev z | Edit first Test* | Test* pct (n/50) | Test* z | Perm->Num Dev | Gap Dev (L2N-Perm) | Perm->Num Test* | Gap Test* (L2N-Perm) | Edit only Dev pct / z |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")

    for rid, arch, folder, seeds, K in SPECS:
        ps = grouped[rid]
        l2n_dev = mean_sd([ps[s]["llm_then_num"]["dev_acc"] for s in seeds])
        l2n_tst = mean_sd([ps[s]["llm_then_num"]["test_acc"] for s in seeds])
        ed_dev = mean_sd([ps[s]["llm_only"]["dev_acc"] for s in seeds])
        ed_tst = mean_sd([ps[s]["llm_only"]["test_acc"] for s in seeds])
        perm_dev = mean_sd([ps[s]["perm_mean"]["dev_acc"] for s in seeds])
        perm_tst = mean_sd([ps[s]["perm_mean"]["test_acc"] for s in seeds])
        gap_dev = mean_sd([ps[s]["llm_then_num"]["dev_acc"] - ps[s]["perm_mean"]["dev_acc"] for s in seeds])
        gap_tst = mean_sd([ps[s]["llm_then_num"]["test_acc"] - ps[s]["perm_mean"]["test_acc"] for s in seeds])

        vs_50 = {}
        for cond_key, agg_d, agg_t in [("llm_then_num", l2n_dev, l2n_tst), ("llm_only", ed_dev, ed_tst)]:
            vs_50[cond_key] = {}
            for sp, mkey, agg in [("dev", "dev_acc", agg_d), ("test", "test_acc", agg_t)]:
                vals = np.array([rand_dist[arch]["per_seed"][str(s)][mkey] for s in RAND_SEEDS])
                dsum = rand_dist[arch]["summary"][mkey]
                vs_50[cond_key][sp] = {
                    "mean": agg["mean"],
                    "dist_mean": dsum["mean"],
                    "dist_sd": dsum["sd"],
                    "empirical_pct_le": float(100.0 * np.mean(vals <= agg["mean"])),
                    "n_beaten_le": int(np.sum(vals <= agg["mean"])),
                    "z_score": float((agg["mean"] - dsum["mean"]) / dsum["sd"]),
                }

        out["rungs"][rid] = {
            "arch": arch, "K": K, "n_seeds": len(seeds),
            "vs_50_seed_dist": vs_50["llm_then_num"],
            "edit_only_vs_50_seed_dist": vs_50["llm_only"],
            "aggregate": {
                "llm_only": {"dev_acc": ed_dev, "test_acc": ed_tst},
                "llm_then_num": {"dev_acc": l2n_dev, "test_acc": l2n_tst},
                "perm_tk_then_num": {"dev_acc": perm_dev, "test_acc": perm_tst},
                "gap_llm_minus_perm": {"dev_acc": gap_dev, "test_acc": gap_tst},
            },
            "per_seed": {str(s): ps[s] for s in seeds},
        }
        v_d = vs_50["llm_then_num"]["dev"]
        v_t = vs_50["llm_then_num"]["test"]
        ve_d = vs_50["llm_only"]["dev"]
        lines.append(
            f"| `{rid}` | {100*l2n_dev['mean']:.2f}% | {v_d['empirical_pct_le']:.0f}% ({v_d['n_beaten_le']}/50) | {v_d['z_score']:+.2f} | "
            f"{100*l2n_tst['mean']:.2f}% | {v_t['empirical_pct_le']:.0f}% ({v_t['n_beaten_le']}/50) | {v_t['z_score']:+.2f} | "
            f"{100*perm_dev['mean']:.2f}% | {100*gap_dev['mean']:+.2f}±{100*gap_dev['sd']:.2f} | "
            f"{100*perm_tst['mean']:.2f}% | {100*gap_tst['mean']:+.2f}±{100*gap_tst['sd']:.2f} | "
            f"{ve_d['empirical_pct_le']:.0f}% / {ve_d['z_score']:+.2f} |"
        )

    out["wall_s"] = time.perf_counter() - t0
    (OUT_DIR / "astra_r3_r4.json").write_text(json.dumps(out, indent=2))
    (OUT_DIR / "astra_r3_r4.md").write_text("\n".join(lines))
    print(f"Done in {out['wall_s']:.2f}s.")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
