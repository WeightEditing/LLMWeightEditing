"""Mechanistic forensics on results/ext_scale_attn640_gemini-4-neon/ ($0 CPU analysis).

Evaluates:
  (a) Overall dev, 200-sentence dev negation slice, non-negation dev, and exploratory test
      across theta0, Num only, LLM only (K=1,2,3), LLM->Num (K=2 matched, K=3), Num->LLM (K=2),
      plus strictly matched K=2 Delta_s = A(T_2(N_G(theta0))) - A(N_G(T_2(theta0))).
  (b) Attention ON vs. OFF (use_attention=False toggle in AttnClassifier) on T_2(theta0),
      T_3(theta0), N_G(T_2(theta0)) (plus N_G(theta0), T_2(N_G(theta0)), N_G(T_3(theta0))).
  (c) Per-tensor edit counts (|delta| > 1e-6) and L2 update norms across
      (E, pos_emb, W_Q, W_K, W_V, b1, W2, b2), plus round summaries across seeds 0-4.

Usage:
    .venv/bin/python scripts/analyze_attn_forensics.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import attn_model, data  # noqa: E402
from src.model import train_adamw  # noqa: E402

PROTOCOL = json.load(open(ROOT / "protocol.json"))
DEFAULT_DIR = ROOT / "results" / "ext_scale_attn640_gemini-4-neon"
NEG = {"not", "n't", "no", "never", "nothing", "none", "without", "nor", "neither", "nobody", "hardly", "barely"}
TENSORS = ["E", "pos_emb", "W_Q", "W_K", "W_V", "b1", "W2", "b2"]


def eval_attn(p: dict, X: np.ndarray, M: np.ndarray, y: np.ndarray, use_attention: bool = True) -> dict:
    m = attn_model.to_module(p)
    m.use_attention = use_attention
    m.eval()
    with torch.no_grad():
        z = m(torch.from_numpy(X), torch.from_numpy(M)).numpy().astype(np.float64)
    z = z - z.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    pred = logp.argmax(1)
    return {
        "acc": float((pred == y).mean()),
        "ce": float(-logp[np.arange(len(y)), y].mean()),
    }


def tensor_delta(a: dict, b: dict) -> dict:
    out = {}
    for t in TENSORS:
        da = np.asarray(b[t], dtype=np.float64) - np.asarray(a[t], dtype=np.float64)
        n_changed = int((np.abs(da) > 1e-6).sum())
        out[t] = {
            "n_changed": n_changed,
            "n_total": int(da.size),
            "frac_changed": float(n_changed / da.size),
            "l2_norm": float(np.linalg.norm(da)),
        }
    return out


def _ms(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "values": [float(x) for x in arr],
    }


def _fmt(d: dict, prec: int = 4) -> str:
    return f"{d['mean']:.{prec}f} ± {d['sd']:.{prec}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--no-test", action="store_true")
    args = ap.parse_args()

    include_test = not args.no_test
    if include_test and not str(PROTOCOL.get("status", "")).startswith("FROZEN"):
        sys.exit("refusing to touch test data: protocol.json status is not FROZEN")

    cfg = json.load(open(args.dir / "config.json"))
    seeds = [int(s) for s in cfg["seeds"]]
    G, lr, wd, batch_size = int(cfg["G"]), float(cfg["lr"]), float(cfg["wd"]), int(cfg["batch_size"])

    d = data.load(include_test=include_test)
    vocab = attn_model.build_vocab(d["features"], d["pool_text"], n_words=640)
    Xp, Mp = attn_model.encode(d["pool_text"], vocab)
    Xd, Md = attn_model.encode(d["dev_text"], vocab)
    yp, yd = d["y_pool"], d["y_dev"]

    neg_dev = np.array([any(t in NEG for t in data.analyzer(s)) for s in d["dev_text"]])
    non_neg_dev = ~neg_dev
    slices: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        "dev": (Xd, Md, yd),
        "dev_neg": (Xd[neg_dev], Md[neg_dev], yd[neg_dev]),
        "dev_non_neg": (Xd[non_neg_dev], Md[non_neg_dev], yd[non_neg_dev]),
    }
    if include_test:
        test_texts = pd.read_csv(ROOT / "data" / "processed" / "test_HIDDEN.csv").text.tolist()
        Xt, Mt = attn_model.encode(test_texts, vocab)
        yt = d["y_test"]
        neg_test = np.array([any(t in NEG for t in data.analyzer(s)) for s in test_texts])
        slices["test"] = (Xt, Mt, yt)
        slices["test_neg"] = (Xt[neg_test], Mt[neg_test], yt[neg_test])
        slices["test_non_neg"] = (Xt[~neg_test], Mt[~neg_test], yt[~neg_test])

    per_seed = {}
    for s in seeds:
        sd = args.dir / f"seed{s}"
        th0 = dict(np.load(sd / "theta0.npz"))
        ng = dict(np.load(sd / "num_only.npz"))

        # Verify deterministic AdamW replay on N_G(theta0)
        ng_rep, _ = train_adamw(th0, Xp, yp, G, lr, wd, s, batch_size=batch_size, M=Mp, arch="attn640")
        replay_diff = max(float(np.abs(ng_rep[k] - ng[k]).max()) for k in ng)
        if replay_diff >= 1e-5:
            raise RuntimeError(f"seed {s}: replay diff {replay_diff:.3e} >= 1e-5")

        r1_init = dict(np.load(sd / "llm_from_init" / "round01_params.npz"))
        r2_init = dict(np.load(sd / "llm_from_init" / "round02_params.npz"))
        r3_init = dict(np.load(sd / "llm_from_init" / "round03_params.npz"))
        r1_post = dict(np.load(sd / "llm_after_num" / "round01_params.npz"))
        r2_post = dict(np.load(sd / "llm_after_num" / "round02_params.npz"))

        l2n_k2, _ = train_adamw(r2_init, Xp, yp, G, lr, wd, s, batch_size=batch_size, M=Mp, arch="attn640")
        l2n_k3, _ = train_adamw(r3_init, Xp, yp, G, lr, wd, s, batch_size=batch_size, M=Mp, arch="attn640")

        conds = {
            "theta0": th0,
            "num_only": ng,
            "llm_only_k1": r1_init,
            "llm_only_k2": r2_init,
            "llm_only_k3": r3_init,
            "llm_then_num_k2": l2n_k2,
            "llm_then_num_k3": l2n_k3,
            "num_then_llm_k2": r2_post,
        }

        acc_eval = {}
        for cname, p in conds.items():
            acc_eval[cname] = {sp: eval_attn(p, *slices[sp], use_attention=True) for sp in slices}

        delta_k2 = {
            sp: float(acc_eval["num_then_llm_k2"][sp]["acc"] - acc_eval["llm_then_num_k2"][sp]["acc"])
            for sp in slices
        }

        # Attention ON vs OFF ablation
        ablate_targets = {
            "T2_theta0": r2_init,
            "T3_theta0": r3_init,
            "NG_T2_theta0": l2n_k2,
            "NG_theta0": ng,
            "T2_NG_theta0": r2_post,
            "NG_T3_theta0": l2n_k3,
        }
        ablation = {}
        for cname, p in ablate_targets.items():
            on = {sp: eval_attn(p, *slices[sp], use_attention=True)["acc"] for sp in slices}
            off = {sp: eval_attn(p, *slices[sp], use_attention=False)["acc"] for sp in slices}
            ablation[cname] = {
                "on": on,
                "off": off,
                "diff_on_minus_off": {sp: float(on[sp] - off[sp]) for sp in slices},
            }

        # Per-tensor deltas
        tdeltas = {
            "init_r1": tensor_delta(th0, r1_init),
            "init_r2": tensor_delta(r1_init, r2_init),
            "init_r3": tensor_delta(r2_init, r3_init),
            "init_cum_k2": tensor_delta(th0, r2_init),
            "init_cum_k3": tensor_delta(th0, r3_init),
            "post_r1": tensor_delta(ng, r1_post),
            "post_r2": tensor_delta(r1_post, r2_post),
            "post_cum_k2": tensor_delta(ng, r2_post),
            "num_only_cum": tensor_delta(th0, ng),
            "l2n_k2_adamw_delta": tensor_delta(r2_init, l2n_k2),
            "l2n_k3_adamw_delta": tensor_delta(r3_init, l2n_k3),
        }

        summaries = {}
        for traj, kr in (("llm_from_init", 3), ("llm_after_num", 2)):
            summaries[traj] = []
            for r in range(1, kr + 1):
                rec = json.load(open(sd / traj / f"round{r:02d}.json"))
                summaries[traj].append({
                    "round": r,
                    "outcome": rec["outcome"],
                    "ce_before": rec["ce_before"],
                    "ce_after": rec["ce_after"],
                    "n_params_changed": rec["n_params_changed"],
                    "summary": rec.get("summary", ""),
                })

        per_seed[str(s)] = {
            "replay_diff": replay_diff,
            "eval": acc_eval,
            "delta_k2": delta_k2,
            "ablation": ablation,
            "tensor_deltas": tdeltas,
            "round_summaries": summaries,
        }

    # Aggregate across seeds
    skeys = [str(s) for s in seeds]
    cond_names = list(per_seed[skeys[0]]["eval"].keys())
    agg_eval = {
        c: {sp: _ms([per_seed[s]["eval"][c][sp]["acc"] for s in skeys]) for sp in slices}
        for c in cond_names
    }
    agg_delta_k2 = {sp: _ms([per_seed[s]["delta_k2"][sp] for s in skeys]) for sp in slices}

    ablate_names = list(per_seed[skeys[0]]["ablation"].keys())
    agg_ablation = {
        c: {
            "on": {sp: _ms([per_seed[s]["ablation"][c]["on"][sp] for s in skeys]) for sp in slices},
            "off": {sp: _ms([per_seed[s]["ablation"][c]["off"][sp] for s in skeys]) for sp in slices},
            "diff_on_minus_off": {
                sp: _ms([per_seed[s]["ablation"][c]["diff_on_minus_off"][sp] for s in skeys]) for sp in slices
            },
        }
        for c in ablate_names
    }

    delta_keys = list(per_seed[skeys[0]]["tensor_deltas"].keys())
    agg_tdeltas = {
        dk: {
            t: {
                "n_changed": _ms([per_seed[s]["tensor_deltas"][dk][t]["n_changed"] for s in skeys]),
                "frac_changed": _ms([per_seed[s]["tensor_deltas"][dk][t]["frac_changed"] for s in skeys]),
                "l2_norm": _ms([per_seed[s]["tensor_deltas"][dk][t]["l2_norm"] for s in skeys]),
                "n_total": per_seed[skeys[0]]["tensor_deltas"][dk][t]["n_total"],
            }
            for t in TENSORS
        }
        for dk in delta_keys
    }

    out = {
        "dir": str(args.dir.relative_to(ROOT)),
        "seeds": seeds,
        "slice_sizes": {sp: int(len(slices[sp][2])) for sp in slices},
        "per_seed": per_seed,
        "aggregate": {
            "eval": agg_eval,
            "delta_k2": agg_delta_k2,
            "ablation": agg_ablation,
            "tensor_deltas": agg_tdeltas,
        },
    }
    json.dump(out, open(args.dir / "forensics.json", "w"), indent=1)

    # Render Markdown report
    cond_labels = [
        ("theta0", "θ0 (init)"),
        ("num_only", "Num only N_G(θ0)"),
        ("llm_only_k1", "LLM only (K=1)"),
        ("llm_only_k2", "LLM only (K=2)"),
        ("llm_only_k3", "LLM only (K=3)"),
        ("llm_then_num_k2", "LLM→Num (K=2 matched)"),
        ("llm_then_num_k3", "LLM→Num (K=3)"),
        ("num_then_llm_k2", "Num→LLM (K=2)"),
    ]
    L = [
        f"# Mechanistic Forensics: `attn640` (`{args.dir.name}`, seeds {seeds[0]}–{seeds[-1]})",
        "",
        f"Slice sizes: dev={len(slices['dev'][2])}, dev negation={len(slices['dev_neg'][2])}, "
        f"dev non-negation={len(slices['dev_non_neg'][2])}"
        + (f"; exploratory test={len(slices['test'][2])} (neg={len(slices['test_neg'][2])}, non-neg={len(slices['test_non_neg'][2])})."
           if include_test else "."),
        "",
        f"## (a) Accuracy Across Conditions & Slices (mean ± SD, {len(seeds)} seeds)",
        "",
        "| Condition | Dev overall (n=872) | Dev negation (n=200) | Dev non-neg (n=672) |"
        + (" Test exploratory (n=1,821) |" if include_test else ""),
        "|---|---|---|---|" + ("---|" if include_test else ""),
    ]
    for k, lab in cond_labels:
        row = f"| {lab} | {_fmt(agg_eval[k]['dev'])} | {_fmt(agg_eval[k]['dev_neg'])} | {_fmt(agg_eval[k]['dev_non_neg'])} |"
        if include_test:
            row += f" {_fmt(agg_eval[k]['test'])} |"
        L.append(row)
    drow = (f"| **Matched K=2 Δ_s = Num→LLM − LLM→Num** | **{_fmt(agg_delta_k2['dev'])}** | "
            f"**{_fmt(agg_delta_k2['dev_neg'])}** | **{_fmt(agg_delta_k2['dev_non_neg'])}** |")
    if include_test:
        drow += f" **{_fmt(agg_delta_k2['test'])}** |"
    L.append(drow)
    L.append("")

    L += [
        "## (b) `no_attention` Toggle Ablation (`use_attention=True` vs `False`)",
        "",
        "| Checkpoint | Dev ON | Dev OFF | Dev (ON − OFF) | Negation-dev ON | Negation-dev OFF | Negation (ON − OFF) |"
        + (" Test ON | Test OFF | Test (ON − OFF) |" if include_test else ""),
        "|---|---|---|---|---|---|---|" + ("---|---|---|" if include_test else ""),
    ]
    abl_labels = [
        ("T2_theta0", "T_2(θ0)"),
        ("T3_theta0", "T_3(θ0)"),
        ("NG_T2_theta0", "N_G(T_2(θ0))"),
        ("NG_T3_theta0", "N_G(T_3(θ0))"),
        ("NG_theta0", "N_G(θ0) [Num only]"),
        ("T2_NG_theta0", "T_2(N_G(θ0)) [Num→LLM]"),
    ]
    for k, lab in abl_labels:
        ab = agg_ablation[k]
        row = (f"| {lab} | {_fmt(ab['on']['dev'])} | {_fmt(ab['off']['dev'])} | {ab['diff_on_minus_off']['dev']['mean']:+.4f} ± {ab['diff_on_minus_off']['dev']['sd']:.4f} | "
               f"{_fmt(ab['on']['dev_neg'])} | {_fmt(ab['off']['dev_neg'])} | {ab['diff_on_minus_off']['dev_neg']['mean']:+.4f} ± {ab['diff_on_minus_off']['dev_neg']['sd']:.4f} |")
        if include_test:
            row += (f" {_fmt(ab['on']['test'])} | {_fmt(ab['off']['test'])} | "
                    f"{ab['diff_on_minus_off']['test']['mean']:+.4f} ± {ab['diff_on_minus_off']['test']['sd']:.4f} |")
        L.append(row)
    L.append("")

    L += [
        f"## (c) Per-Tensor Edit Counts & L2 Update Norms (mean ± SD across {len(seeds)} seeds)",
        "",
        "### Per-Round & Cumulative L2 Update Norms `||Δtensor||_2`",
        "",
        "| Transition | " + " | ".join(TENSORS) + " |",
        "|---|" + "---|" * len(TENSORS),
    ]
    t_labels = [
        ("init_r1", "LLM-init round 1"),
        ("init_r2", "LLM-init round 2"),
        ("init_r3", "LLM-init round 3"),
        ("init_cum_k3", "LLM-init cum (T_3 − θ0)"),
        ("num_only_cum", "Num-only cum (N_G − θ0)"),
        ("l2n_k2_adamw_delta", "LLM→Num AdamW (N_G(T_2) − T_2)"),
        ("post_r1", "Num→LLM round 1"),
        ("post_r2", "Num→LLM round 2"),
        ("post_cum_k2", "Num→LLM cum (T_2(N_G) − N_G)"),
    ]
    for dk, lab in t_labels:
        vals = " | ".join(_fmt(agg_tdeltas[dk][t]["l2_norm"], 2) for t in TENSORS)
        L.append(f"| {lab} | {vals} |")
    L.append("")

    L += [
        "### Per-Tensor Changed Parameter Counts (`|Δ| > 1e-6`, mean ± SD / total)",
        "",
        "| Transition | " + " | ".join(f"{t} ({agg_tdeltas['init_r1'][t]['n_total']})" for t in TENSORS) + " |",
        "|---|" + "---|" * len(TENSORS),
    ]
    for dk, lab in t_labels:
        vals = " | ".join(f"{agg_tdeltas[dk][t]['n_changed']['mean']:.1f} ± {agg_tdeltas[dk][t]['n_changed']['sd']:.1f}"
                          for t in TENSORS)
        L.append(f"| {lab} | {vals} |")
    L.append("")

    L += [
        f"### Editor Round Summaries Across Seeds {seeds[0]}–{seeds[-1]}",
        "",
        "| Seed | Trajectory | Round | Outcome | Feedback CE | Params Changed | Summary |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in skeys:
        for traj, lab in (("llm_from_init", "LLM from θ0"), ("llm_after_num", "Num → LLM")):
            for item in per_seed[s]["round_summaries"][traj]:
                L.append(f"| {s} | {lab} | {item['round']} | {item['outcome']} | "
                         f"{item['ce_before']:.4f} → {item['ce_after']:.4f} | {item['n_params_changed']} | {item['summary']} |")

    md = "\n".join(L) + "\n"
    (args.dir / "forensics.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
