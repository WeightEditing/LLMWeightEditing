"""Build all conditions from saved checkpoints and compute the metrics (proposal Sec. 6).

Conditions per seed s (theta_0 = init_params(s)):
  num_only        N_G(theta_0)                       (saved by run_editing)
  llm_only        T_K(theta_0)                       (final round of llm_from_init)
  num_then_llm    T_K(N_G(theta_0))                  (final round of llm_after_num)
  llm_then_num    N_G(T_K(theta_0))                  (computed here; same batch order as num_only)
Compatibility:   N_G(T_K(theta_0); m*lr) and random-start N_G(theta_0; m*lr), m in {1, .1, .01}
Controls:        continued AdamW from N_G(theta_0) for the editing wall-clock of num_then_llm
                 (capped); random sparse perturbation from N_G(theta_0) (and from theta_0) with
                 the same K candidate evaluations and acceptance rule.

usage: python scripts/analyze.py pilot|main [--test]
  --test is refused unless protocol.json status starts with "FROZEN".
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data  # noqa: E402
from src.controls import random_sparse_search  # noqa: E402
from src.model import N_PARAMS, evaluate, init_params, metrics, train_adamw  # noqa: E402

P = json.load(open(ROOT / "protocol.json"))
CURVE_STEPS = [0, 10, 25, 50, 100, 150, 200, 300, 400, 500, 750, 1000]


def load_traj(path: Path, K: int):
    recs = [json.load(open(path / f"round{k:02d}.json")) for k in range(1, K + 1)]
    final = dict(np.load(path / f"round{K:02d}_params.npz"))
    per_round = [dict(np.load(path / f"round{k:02d}_params.npz")) for k in range(0, K + 1)]
    return final, recs, per_round


def traj_cost(recs):
    u = lambda key: int(sum((r["usage"].get(key) or 0) for r in recs))  # noqa: E731
    return {"rounds": len(recs),
            "accepted": sum(r["outcome"] == "accepted" for r in recs),
            "rejected": sum(r["outcome"] == "rejected" for r in recs),
            "invalid": sum(r["outcome"] == "invalid" for r in recs),
            "params_changed_accepted": int(sum(r["n_params_changed"] for r in recs if r["outcome"] == "accepted")),
            "editor_input_tokens": u("input_tokens") + u("cache_creation_input_tokens") + u("cache_read_input_tokens"),
            "editor_output_tokens": u("output_tokens"),
            "editor_thinking_tokens": u("thinking_tokens"),
            "editor_cost_usd": float(sum(r["cost_usd"] or 0 for r in recs)),
            "editor_wall_s": float(sum(r["wall_s"] for r in recs)),
            "target_forward_examples": 128 * 2 * len(recs),  # current-state eval for prompt + 1 candidate eval
            "backward_steps": 0}


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    sd = x.std(ddof=1) if n > 1 else 0.0
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else float("nan")
    # exact two-sided sign-flip permutation test of mean = 0
    signs = np.array(np.meshgrid(*[[-1, 1]] * n)).reshape(n, -1).T
    perm = np.abs((signs * x).mean(1))
    p = float((perm >= abs(m) - 1e-12).mean())
    return {"mean": float(m), "sd": float(sd), "ci95": [float(m - h), float(m + h)], "perm_p": p,
            "n_pos": int((x > 0).sum()), "n_neg": int((x < 0).sum()), "values": x.tolist()}


def flip_stats(pred_before, pred_after, y):
    rb, ra = pred_before == y, pred_after == y
    return {"corrected": int((~rb & ra).sum()), "introduced": int((rb & ~ra).sum()),
            "net": int((~rb & ra).sum() - (rb & ~ra).sum()), "n": int(len(y))}


def retention(pred_src, pred_after, pred_ref, y):
    """Of examples correct under src (e.g. LLM-written), fraction still correct after training,
    vs. fraction a reference model (random-start training) gets right on the same examples."""
    m = pred_src == y
    return {"n_src_correct": int(m.sum()),
            "retained": float((pred_after[m] == y[m]).mean()) if m.any() else float("nan"),
            "reference": float((pred_ref[m] == y[m]).mean()) if m.any() else float("nan"),
            "pred_agreement_with_src": float((pred_after == pred_src).mean())}


def rel_dist(a, b):
    va = np.concatenate([a[k].ravel() for k in sorted(a)])
    vb = np.concatenate([b[k].ravel() for k in sorted(b)])
    return float(np.linalg.norm(va - vb) / (np.linalg.norm(vb) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["pilot", "main"])
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.test and not str(P.get("status", "")).startswith("FROZEN"):
        sys.exit("refusing to touch test data: protocol not frozen")
    cfg = P[a.phase]
    K, G, lr, wd = cfg["K"], P["G"], P["lr"], P["wd"]
    sigma, frac = P["perturbation"]["sigma"], P["perturbation"]["frac"]
    d = data.load(include_test=a.test)
    Xp, yp = d["X_pool"], d["y_pool"]
    fb = d["feedback_idx"]
    splits = {"dev": (d["X_dev"], d["y_dev"]), "feedback": (Xp[fb], yp[fb])}
    if a.test:
        splits["test"] = (d["X_test"], d["y_test"])
    out = ROOT / "results" / a.phase
    seeds_out = {}
    for s in cfg["seeds"]:
        sd = out / f"seed{s}"
        th0 = init_params(s)
        ng = dict(np.load(sd / "num_only.npz"))
        llm, recs_a, rounds_a = load_traj(sd / "llm_from_init", K)
        n2l, recs_b, rounds_b = load_traj(sd / "llm_after_num", K)
        devfn = lambda p: metrics(p, d["X_dev"], d["y_dev"])  # noqa: E731
        l2n, log_l2n = train_adamw(llm, Xp, yp, G, lr, wd, s, eval_fn=devfn, eval_steps=CURVE_STEPS)
        _, log_ng = train_adamw(th0, Xp, yp, G, lr, wd, s, eval_fn=devfn, eval_steps=CURVE_STEPS)
        conds = {"theta0": th0, "num_only": ng, "llm_only": llm, "num_then_llm": n2l, "llm_then_num": l2n}
        # compatibility: lr multipliers
        compat = {}
        for mult in P["lr_continuation_multipliers"]:
            q, lq = train_adamw(llm, Xp, yp, G, lr * mult, wd, s, eval_fn=devfn, eval_steps=CURVE_STEPS)
            r, lr_ = train_adamw(th0, Xp, yp, G, lr * mult, wd, s, eval_fn=devfn, eval_steps=CURVE_STEPS)
            conds[f"llm_then_num_x{mult:g}"] = q
            conds[f"num_only_x{mult:g}"] = r
            compat[f"{mult:g}"] = {"curve_llm_then_num": lq["curve"], "curve_random_start": lr_["curve"]}
        # controls
        cost_b = traj_cost(recs_b)
        cont, lc = train_adamw(ng, Xp, yp, P["matched_wallclock_cap_steps"], lr, wd, s,
                               time_budget_s=cost_b["editor_wall_s"])
        conds["num_continued_wallclock"] = cont
        pert, plog = random_sparse_search(ng, Xp[fb], yp[fb], K, sigma, s, frac)
        conds["num_then_perturb"] = pert
        pert0, plog0 = random_sparse_search(th0, Xp[fb], yp[fb], K, sigma, s, frac)
        conds["perturb_only"] = pert0

        res = {"metrics": {}, "flips": {}, "retention": {}, "curves": {}, "costs": {}}
        for split, (X, y) in splits.items():
            ev = {c: evaluate(p, X, y) for c, p in conds.items()}
            res["metrics"][split] = {c: {k: e[k] for k in ("acc", "f1", "ce")} for c, e in ev.items()}
            res["flips"][split] = {
                "num_only->num_then_llm": flip_stats(ev["num_only"]["pred"], ev["num_then_llm"]["pred"], y),
                "num_only->num_then_perturb": flip_stats(ev["num_only"]["pred"], ev["num_then_perturb"]["pred"], y),
                "num_only->num_continued_wallclock": flip_stats(ev["num_only"]["pred"], ev["num_continued_wallclock"]["pred"], y),
                "theta0->llm_only": flip_stats(ev["theta0"]["pred"], ev["llm_only"]["pred"], y),
            }
            res["retention"][split] = {
                f"x{m:g}": retention(ev["llm_only"]["pred"], ev[f"llm_then_num_x{m:g}"]["pred"],
                                     ev[f"num_only_x{m:g}"]["pred"], y)
                for m in P["lr_continuation_multipliers"]}
            # per-round trajectory metrics
            res.setdefault("rounds", {})[split] = {
                "llm_from_init": [metrics(p, X, y) for p in rounds_a],
                "llm_after_num": [metrics(p, X, y) for p in rounds_b]}
        res["param_rel_change"] = {
            f"x{m:g}": rel_dist(conds[f"llm_then_num_x{m:g}"], llm) for m in P["lr_continuation_multipliers"]}
        res["param_rel_change"]["num_then_llm_vs_num_only"] = rel_dist(n2l, ng)
        res["curves"] = {"llm_then_num": log_l2n["curve"], "num_only": log_ng["curve"], "compat": compat}
        cost_a = traj_cost(recs_a)
        res["costs"] = {
            "llm_from_init": cost_a, "llm_after_num": cost_b,
            "numerical_G": {"backward_steps": G, "target_forward_examples": G * 64},
            "num_continued_wallclock": {"steps": lc["steps"], "wall_s": lc["wall_s"],
                                        "budget_s": cost_b["editor_wall_s"],
                                        "capped": lc["steps"] >= P["matched_wallclock_cap_steps"]},
            "perturb": {"accepted": sum(r["accepted"] for r in plog), "rounds": K,
                        "target_forward_examples": 128 * K},
            "perturb_only": {"accepted": sum(r["accepted"] for r in plog0)},
        }
        seeds_out[s] = res
        print(f"seed {s}: " + "  ".join(f"{split}: " + " ".join(
            f"{c}={res['metrics'][split][c]['acc']:.3f}" for c in
            ["num_only", "llm_only", "num_then_llm", "llm_then_num"]) for split in splits))

    # ------------------------------------------------------------------ aggregate
    agg = {}
    seeds = cfg["seeds"]
    cond_names = list(seeds_out[seeds[0]]["metrics"]["dev"].keys())
    for split in splits:
        agg[split] = {}
        for c in cond_names:
            agg[split][c] = {k: {"mean": float(np.mean([seeds_out[s]["metrics"][split][c][k] for s in seeds])),
                                 "sd": float(np.std([seeds_out[s]["metrics"][split][c][k] for s in seeds], ddof=1))}
                             for k in ("acc", "f1", "ce")}
        A = lambda c: np.array([seeds_out[s]["metrics"][split][c]["acc"] for s in seeds])  # noqa: E731
        agg[split]["paired"] = {
            "Delta_s = A(num_then_llm) - A(llm_then_num)": ci(A("num_then_llm") - A("llm_then_num")),
            "num_then_llm - num_only": ci(A("num_then_llm") - A("num_only")),
            "llm_then_num - num_only": ci(A("llm_then_num") - A("num_only")),
            "llm_only - num_only": ci(A("llm_only") - A("num_only")),
            "num_then_llm - num_then_perturb": ci(A("num_then_llm") - A("num_then_perturb")),
            "num_then_llm - num_continued_wallclock": ci(A("num_then_llm") - A("num_continued_wallclock")),
            **{f"llm_then_num_x{m:g} - num_only_x{m:g}": ci(A(f"llm_then_num_x{m:g}") - A(f"num_only_x{m:g}"))
               for m in P["lr_continuation_multipliers"]},
        }
    summary = {"phase": a.phase, "K": K, "G": G, "lr": lr, "wd": wd, "sigma": sigma,
               "seeds": seeds, "aggregate": agg, "per_seed": seeds_out, "n_params": N_PARAMS,
               "test_evaluated": a.test}
    fn = out / ("summary_with_test.json" if a.test else "summary_dev.json")
    json.dump(summary, open(fn, "w"), indent=1, default=float)
    print(f"wrote {fn}")


if __name__ == "__main__":
    main()
