"""Build all conditions from saved checkpoints and compute the metrics (proposal Sec. 6).

Conditions per seed s (theta_0 = init_params(s, arch)):
  num_only        N_G(theta_0)                       (saved by run_editing)
  llm_only        T_K(theta_0)                       (final round of llm_from_init)
  num_then_llm    T_K(N_G(theta_0))                  (final round of llm_after_num)
  llm_then_num    N_G(T_K(theta_0))                  (computed here; same batch order as num_only)
Compatibility:   N_G(T_K(theta_0); m*lr) and random-start N_G(theta_0; m*lr), m in {1, .1, .01}
Controls:        continued AdamW from N_G(theta_0) for the editing wall-clock of num_then_llm
                 (capped); random sparse perturbation from N_G(theta_0) (and from theta_0) with
                 the same K candidate evaluations and acceptance rule.

usage: python scripts/analyze.py pilot|main|<folder> [--test] [--outdir DIR]
  --test is refused unless protocol.json status starts with "FROZEN".
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import attn_model, data  # noqa: E402
from src.controls import random_sparse_search  # noqa: E402
from src.editor import gemini_cost_usd  # noqa: E402
from src.model import ARCH_HPARAMS, evaluate, infer_arch, init_params, metrics, train_adamw  # noqa: E402

P = json.load(open(ROOT / "protocol.json"))
CURVE_STEPS = [0, 10, 25, 50, 100, 150, 200, 300, 400, 500, 750, 1000]


def resolve_target(target: str) -> Path:
    p = Path(target)
    if p.is_dir():
        return p
    if (ROOT / target).is_dir():
        return ROOT / target
    if (ROOT / "results" / target).is_dir():
        return ROOT / "results" / target
    sys.exit(f"target directory not found: {target}")


def _completed_rounds(traj_dir: Path) -> int:
    k = 0
    while (traj_dir / f"round{k + 1:02d}.json").exists() and (traj_dir / f"round{k + 1:02d}_params.npz").exists():
        k += 1
    return k


def load_run_meta(out: Path) -> dict:
    cfg_path = out / "config.json"
    if cfg_path.exists():
        c = json.load(open(cfg_path))
        return {
            "arch": c.get("arch", "mlp"),
            "seeds": list(c["seeds"]),
            "k_init": int(c["k_init"]),
            "k_post": int(c["k_post"]),
            "G": int(c["G"]),
            "lr": float(c["lr"]),
            "wd": float(c["wd"]),
            "batch_size": int(c.get("batch_size", P["batch_size"])),
        }
    if out.name in ("pilot", "main"):
        cfg = P[out.name]
        return {
            "arch": "mlp",
            "seeds": list(cfg["seeds"]),
            "k_init": int(cfg["K"]),
            "k_post": int(cfg["K"]),
            "G": int(P["G"]),
            "lr": float(P["lr"]),
            "wd": float(P["wd"]),
            "batch_size": int(P["batch_size"]),
        }
    seeds = sorted(int(m.group(1)) for p in out.iterdir()
                   if p.is_dir() and (m := re.fullmatch(r"seed(\d+)", p.name)))
    if not seeds:
        sys.exit(f"no seed directories found in {out}")
    sd0 = out / f"seed{seeds[0]}"
    arch = infer_arch(dict(np.load(sd0 / "theta0.npz")))
    hp = ARCH_HPARAMS.get(arch, {})
    return {
        "arch": arch,
        "seeds": seeds,
        "k_init": _completed_rounds(sd0 / "llm_from_init"),
        "k_post": _completed_rounds(sd0 / "llm_after_num"),
        "G": int(hp.get("G", P["G"])),
        "lr": float(hp.get("lr", P["lr"])),
        "wd": float(hp.get("wd", P["wd"])),
        "batch_size": int(hp.get("batch_size", P["batch_size"])),
    }


def load_traj(path: Path, K: int):
    recs = [json.load(open(path / f"round{k:02d}.json")) for k in range(1, K + 1)]
    final = dict(np.load(path / f"round{K:02d}_params.npz"))
    per_round = [dict(np.load(path / f"round{k:02d}_params.npz")) for k in range(0, K + 1)]
    return final, recs, per_round


def _rec_input_tokens(r: dict) -> int:
    u = r.get("usage") or {}
    if str(r.get("editor_model", "")).startswith("gemini"):
        return int(u.get("input_tokens") or 0)
    return int((u.get("input_tokens") or 0)
               + (u.get("cache_creation_input_tokens") or 0)
               + (u.get("cache_read_input_tokens") or 0))


def _rec_cost_usd(r: dict, p: Path) -> float:
    if r.get("cost_usd") is not None:
        return float(r["cost_usd"])
    model = str(r.get("editor_model", ""))
    u = r.get("usage") or {}
    if model.startswith("gemini") and u:
        import time
        day = time.strftime("%Y-%m-%d", time.localtime(p.stat().st_mtime))
        c = gemini_cost_usd(model, {
            "promptTokenCount": u.get("input_tokens") or 0,
            "cachedContentTokenCount": u.get("cache_read_input_tokens") or 0,
            "candidatesTokenCount": u.get("output_tokens") or 0,
        }, day=day)
        if c is not None:
            return float(c)
    return 0.0


def traj_cost(recs, traj_dir: Path | None = None):
    u = lambda key: int(sum(((r.get("usage") or {}).get(key) or 0) for r in recs))  # noqa: E731
    costs = [_rec_cost_usd(r, (traj_dir / f"round{i + 1:02d}.json") if traj_dir else Path("."))
             for i, r in enumerate(recs)]
    return {"rounds": len(recs),
            "accepted": sum(r["outcome"] == "accepted" for r in recs),
            "rejected": sum(r["outcome"] == "rejected" for r in recs),
            "invalid": sum(r["outcome"] == "invalid" for r in recs),
            "params_changed_accepted": int(sum(r["n_params_changed"] for r in recs if r["outcome"] == "accepted")),
            "editor_input_tokens": int(sum(_rec_input_tokens(r) for r in recs)),
            "editor_output_tokens": u("output_tokens"),
            "editor_thinking_tokens": u("thinking_tokens"),
            "editor_cost_usd": float(sum(costs)),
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
    ap.add_argument("phase", help="pilot, main, or any results folder name/path (e.g. pilot_gemini-4-neon)")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--outdir", type=Path, default=None, help="optional directory to write summary JSON")
    a = ap.parse_args()
    if a.test and not str(P.get("status", "")).startswith("FROZEN"):
        sys.exit("refusing to touch test data: protocol not frozen")
    out = resolve_target(a.phase)
    meta = load_run_meta(out)
    arch = meta["arch"]
    seeds = meta["seeds"]
    k_init, k_post = meta["k_init"], meta["k_post"]
    k_matched = min(k_init, k_post)
    G, lr, wd, batch_size = meta["G"], meta["lr"], meta["wd"], meta["batch_size"]
    sigma, frac = P["perturbation"]["sigma"], P["perturbation"]["frac"]

    d = data.load(include_test=a.test)
    fb = d["feedback_idx"]
    if arch == "attn640":
        vocab = attn_model.build_vocab(d["features"], d["pool_text"], n_words=640)
        Xp, Mp = attn_model.encode(d["pool_text"], vocab)
        Xd, Md = attn_model.encode(d["dev_text"], vocab)
        yp = d["y_pool"]
        splits = {"dev": (Xd, d["y_dev"], Md), "feedback": (Xp[fb], yp[fb], Mp[fb])}
        if a.test:
            test_texts = pd.read_csv(ROOT / "data" / "processed" / "test_HIDDEN.csv").text.tolist()
            Xt, Mt = attn_model.encode(test_texts, vocab)
            splits["test"] = (Xt, d["y_test"], Mt)
        devfn = lambda p: metrics(p, Xd, d["y_dev"], M=Md, arch=arch)  # noqa: E731
        Mp_fb = Mp[fb]
    else:
        Xp, yp, Mp, Mp_fb = d["X_pool"], d["y_pool"], None, None
        splits = {"dev": (d["X_dev"], d["y_dev"], None), "feedback": (Xp[fb], yp[fb], None)}
        if a.test:
            splits["test"] = (d["X_test"], d["y_test"], None)
        devfn = lambda p: metrics(p, d["X_dev"], d["y_dev"], arch=arch)  # noqa: E731

    seeds_out = {}
    n_params = None
    for s in seeds:
        sd = out / f"seed{s}"
        th0 = init_params(s, arch=arch)
        if n_params is None:
            n_params = int(sum(v.size for v in th0.values()))
        ng = dict(np.load(sd / "num_only.npz"))
        llm, recs_a, rounds_a = load_traj(sd / "llm_from_init", k_init)
        n2l, recs_b, rounds_b = load_traj(sd / "llm_after_num", k_post)
        l2n, log_l2n = train_adamw(llm, Xp, yp, G, lr, wd, s, batch_size=batch_size,
                                   eval_fn=devfn, eval_steps=CURVE_STEPS, M=Mp, arch=arch)
        _, log_ng = train_adamw(th0, Xp, yp, G, lr, wd, s, batch_size=batch_size,
                                eval_fn=devfn, eval_steps=CURVE_STEPS, M=Mp, arch=arch)
        conds = {"theta0": th0, "num_only": ng, "llm_only": llm, "num_then_llm": n2l, "llm_then_num": l2n}
        if k_matched != k_init:
            llm_m = rounds_a[k_matched]
            l2n_m, _ = train_adamw(llm_m, Xp, yp, G, lr, wd, s, batch_size=batch_size, M=Mp, arch=arch)
            conds["llm_only_matched"] = llm_m
            conds["llm_then_num_matched"] = l2n_m
        # compatibility: lr multipliers
        compat = {}
        for mult in P["lr_continuation_multipliers"]:
            q, lq = train_adamw(llm, Xp, yp, G, lr * mult, wd, s, batch_size=batch_size,
                                eval_fn=devfn, eval_steps=CURVE_STEPS, M=Mp, arch=arch)
            r, lr_ = train_adamw(th0, Xp, yp, G, lr * mult, wd, s, batch_size=batch_size,
                                 eval_fn=devfn, eval_steps=CURVE_STEPS, M=Mp, arch=arch)
            conds[f"llm_then_num_x{mult:g}"] = q
            conds[f"num_only_x{mult:g}"] = r
            compat[f"{mult:g}"] = {"curve_llm_then_num": lq["curve"], "curve_random_start": lr_["curve"]}
        # controls
        cost_b = traj_cost(recs_b, sd / "llm_after_num")
        cont, lc = train_adamw(ng, Xp, yp, P["matched_wallclock_cap_steps"], lr, wd, s,
                               batch_size=batch_size, time_budget_s=cost_b["editor_wall_s"],
                               M=Mp, arch=arch)
        conds["num_continued_wallclock"] = cont
        pert, plog = random_sparse_search(ng, Xp[fb], yp[fb], k_post, sigma, s, frac, M=Mp_fb, arch=arch)
        conds["num_then_perturb"] = pert
        pert0, plog0 = random_sparse_search(th0, Xp[fb], yp[fb], k_init, sigma, s, frac, M=Mp_fb, arch=arch)
        conds["perturb_only"] = pert0

        res = {"metrics": {}, "flips": {}, "retention": {}, "curves": {}, "costs": {}}
        for split, (X, y, M_sp) in splits.items():
            ev = {c: evaluate(p, X, y, M=M_sp, arch=arch) for c, p in conds.items()}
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
                "llm_from_init": [metrics(p, X, y, M=M_sp, arch=arch) for p in rounds_a],
                "llm_after_num": [metrics(p, X, y, M=M_sp, arch=arch) for p in rounds_b]}
        res["param_rel_change"] = {
            f"x{m:g}": rel_dist(conds[f"llm_then_num_x{m:g}"], llm) for m in P["lr_continuation_multipliers"]}
        res["param_rel_change"]["num_then_llm_vs_num_only"] = rel_dist(n2l, ng)
        res["curves"] = {"llm_then_num": log_l2n["curve"], "num_only": log_ng["curve"], "compat": compat}
        cost_a = traj_cost(recs_a, sd / "llm_from_init")
        res["costs"] = {
            "llm_from_init": cost_a, "llm_after_num": cost_b,
            "numerical_G": {"backward_steps": G, "target_forward_examples": G * batch_size},
            "num_continued_wallclock": {"steps": lc["steps"], "wall_s": lc["wall_s"],
                                        "budget_s": cost_b["editor_wall_s"],
                                        "capped": lc["steps"] >= P["matched_wallclock_cap_steps"]},
            "perturb": {"accepted": sum(r["accepted"] for r in plog), "rounds": k_post,
                        "target_forward_examples": 128 * k_post},
            "perturb_only": {"accepted": sum(r["accepted"] for r in plog0)},
        }
        seeds_out[s] = res
        print(f"seed {s}: " + "  ".join(f"{split}: " + " ".join(
            f"{c}={res['metrics'][split][c]['acc']:.3f}" for c in
            ["num_only", "llm_only", "num_then_llm", "llm_then_num"]) for split in splits))

    # ------------------------------------------------------------------ aggregate
    agg = {}
    cond_names = list(seeds_out[seeds[0]]["metrics"]["dev"].keys())
    l2n_key = "llm_then_num_matched" if k_matched != k_init else "llm_then_num"
    for split in splits:
        agg[split] = {}
        for c in cond_names:
            agg[split][c] = {k: {"mean": float(np.mean([seeds_out[s]["metrics"][split][c][k] for s in seeds])),
                                 "sd": float(np.std([seeds_out[s]["metrics"][split][c][k] for s in seeds], ddof=1))}
                             for k in ("acc", "f1", "ce")}
        A = lambda c: np.array([seeds_out[s]["metrics"][split][c]["acc"] for s in seeds])  # noqa: E731
        agg[split]["paired"] = {
            "Delta_s = A(num_then_llm) - A(llm_then_num)": ci(A("num_then_llm") - A(l2n_key)),
            "num_then_llm - num_only": ci(A("num_then_llm") - A("num_only")),
            "llm_then_num - num_only": ci(A("llm_then_num") - A("num_only")),
            "llm_only - num_only": ci(A("llm_only") - A("num_only")),
            "num_then_llm - num_then_perturb": ci(A("num_then_llm") - A("num_then_perturb")),
            "num_then_llm - num_continued_wallclock": ci(A("num_then_llm") - A("num_continued_wallclock")),
            **{f"llm_then_num_x{m:g} - num_only_x{m:g}": ci(A(f"llm_then_num_x{m:g}") - A(f"num_only_x{m:g}"))
               for m in P["lr_continuation_multipliers"]},
        }
    summary = {"phase": out.name, "arch": arch, "K": k_matched, "k_init": k_init, "k_post": k_post,
               "k_matched": k_matched, "G": G, "lr": lr, "wd": wd, "batch_size": batch_size, "sigma": sigma,
               "seeds": seeds, "aggregate": agg, "per_seed": seeds_out, "n_params": n_params,
               "test_evaluated": a.test}
    write_dir = a.outdir or out
    write_dir.mkdir(parents=True, exist_ok=True)
    fn = write_dir / ("summary_with_test.json" if a.test else "summary_dev.json")
    json.dump(summary, open(fn, "w"), indent=1, default=float)
    print(f"wrote {fn}")


if __name__ == "__main__":
    main()
