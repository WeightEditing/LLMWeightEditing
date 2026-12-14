"""Offline diagnostics for the first two edits of each no-tool trajectory.

Run with .venv/bin/python -B scripts/report_diagnostics.py. Round counts and
recorded USD are summed. Other summaries report means and sample SDs over seeds.
Post deltas are Num→LLM minus Num. R4 ablations are normal minus uniform attention
with all weights fixed, using the repository's negation-word slice. Accuracy
levels are proportions, differences are percentage points, CE is in nats.
Only main has a frozen test split. All other test evaluations are exploratory.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.ext_attn_circuit_probe import NEG, eval_logits_acc_ce, forward_mode  # noqa: E402
from scripts.ext_random_baselines import prepare_datasets  # noqa: E402
from src import data  # noqa: E402
from src.model import evaluate, train_adamw  # noqa: E402

RESULTS = ROOT / "results"
OUT = RESULTS / "report_diagnostics"
COHORTS = {
    "R1 Gemini": "ext_scale_logreg_gemini-4-neon",
    "R2 Claude": "main",
    "R2 Gemini": "pilot_gemini-4-neon",
    "R3 Gemini": "ext_scale_deepmlp_gemini-4-neon",
    "R3 Astra": "ext_scale_deepmlp_gpt-6.2-astra_n8",
    "R4 Gemini": "ext_scale_attn640_gemini-4-neon",
    "R4 Astra": "ext_scale_attn640_gpt-6.2-astra_n8",
}


def load(path):
    with np.load(path) as saved:
        return dict(saved)


def save(name, rows, groups, sums=()):
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{name}_seeds.csv", index=False, float_format="%.10g")
    specs = {"n": ("seed", "nunique")}
    for field in df.columns:
        if field not in [*groups, "seed"]:
            for op in (["sum"] if field in sums else ["mean", "std"]):
                specs[f"{field}_{op}"] = (field, op)
    stats = df.groupby(groups, sort=False, as_index=False).agg(**specs)
    stats.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")


def r4_diagnostics(base, sd, cfg, ds, neg, num, post, reference, tensors, ablations):
    mid = load(sd / "llm_after_num/round01_params.npz")
    init = load(sd / "llm_from_init/round02_params.npz")
    for name in num:
        # Count any retained change across either step, including changes later undone.
        changed = (abs(mid[name] - num[name]) > 1e-6) | (abs(post[name] - mid[name]) > 1e-6)
        tensors.append(dict(**base, tensor=name, seeds_touched=int(changed.any()),
                            entries_touched=int(changed.sum()), entries_total=changed.size))
    # Gemini has no saved continuation weights. Replay both with the same CPU code.
    trained, _ = train_adamw(init, ds["Xp"], ds["yp"], cfg["G"], cfg["lr"], cfg["wd"],
                             base["seed"], batch_size=cfg["batch_size"], M=ds["Mp"], arch="attn640")
    for condition, p in (("num_only", num), ("llm_only", init),
                         ("llm_then_num", trained), ("num_then_llm", post)):
        for split, key in (("dev", "d"), ("test", "t")):
            X, M, y = ds["X" + key], ds["M" + key], ds["y" + key]
            normal, _ = forward_mode(p, X, M, "normal")
            uniform, _ = forward_mode(p, X, M, "uniform")
            if condition == "llm_then_num":
                np.testing.assert_allclose((normal.argmax(1) == y).mean(), reference[split]["acc"],
                                           rtol=0, atol=1e-12, err_msg=str(base))
            for suffix, mask in (("", slice(None)), ("_neg", neg[split]), ("_other", ~neg[split])):
                a = eval_logits_acc_ce(normal[mask], y[mask])
                b = eval_logits_acc_ce(uniform[mask], y[mask])
                ablations.append(dict(**base, condition=condition, split=split + suffix,
                                      examples=len(y[mask]), acc_normal=a["acc"], acc_uniform=b["acc"],
                                      delta_pp=100 * (a["acc"] - b["acc"]), delta_ce=a["ce"] - b["ce"]))


def main():
    protocol = json.loads((ROOT / "protocol.json").read_text())
    if not protocol["status"].startswith("FROZEN"):
        raise RuntimeError("Test scoring requires the frozen protocol")
    d = data.load(include_test=True)
    datasets = prepare_datasets(d)
    texts = {"dev": d["dev_text"], "test": pd.read_csv(data.OUT / "test_HIDDEN.csv").text}
    neg = {k: np.array([bool(NEG.intersection(data.analyzer(s))) for s in v]) for k, v in texts.items()}
    refs = {r["name"]: r for r in json.loads((RESULTS / "ext_trajectories/summary.json").read_text())["runs"]}
    costs, changes, tensors, ablations = [], [], [], []
    for cohort, name in COHORTS.items():
        folder = RESULTS / name
        cfg = ({"arch": "mlp", "seeds": protocol["main"]["seeds"]} if name == "main"
               else json.loads((folder / "config.json").read_text()))
        arch = cfg["arch"]
        ds = datasets[arch]
        if name.endswith("_n8"):
            refs[name] = json.loads((folder / "summary_with_test.json").read_text())
        if cfg["seeds"] != refs[name]["seeds"]:
            raise ValueError(f"Seed mismatch for {cohort}")
        for seed in cfg["seeds"]:
            sd = folder / f"seed{seed}"
            base = dict(cohort=cohort, seed=seed)
            trajectories = {}
            for phase, path in (("init", "llm_from_init"), ("post", "llm_after_num")):
                edits = [json.loads((sd / path / f"round{i:02d}.json").read_text()) for i in (1, 2)]
                if any(r.get("tools") or r.get("tool_calls") for r in edits):
                    raise ValueError(f"Unexpected tool use in {sd / path}")
                outcomes = [r["outcome"] for r in edits]
                if not set(outcomes) <= {"accepted", "rejected", "invalid"}:
                    raise ValueError(f"Unknown edit outcome in {sd / path}")
                trajectories[phase] = edits
                usd = sum(r["cost_usd"] for r in edits)
                costs.append(dict(**base, phase=phase, accepted=outcomes.count("accepted"),
                                  rejected=outcomes.count("rejected"), invalid=outcomes.count("invalid"),
                                  usd=usd, usd_per_seed=usd))
            num = load(sd / "num_only.npz")
            post = load(sd / "llm_after_num/round02_params.npz")
            post_edits = trajectories["post"]
            ref = refs[name]["per_seed"][str(seed)]["iso_rounds"]["2"]
            for split, key in (("feedback", "fb"), ("dev", "d"), ("test", "t")):
                y = ds["y" + key]
                a, b = (evaluate(p, ds["X" + key], y, M=ds["M" + key], arch=arch) for p in (num, post))
                np.testing.assert_allclose(b["acc"], ref["num_then_llm"][split]["acc"], rtol=0, atol=1e-12)
                if split == "feedback":
                    np.testing.assert_allclose([a["ce"], b["ce"]], [post_edits[0]["ce_before"], post_edits[1]["ce_after"]],
                                               rtol=0, atol=1e-8)
                changes.append(dict(**base, split=split, acc_before=a["acc"], acc_after=b["acc"],
                                    delta_pp=100 * (b["acc"] - a["acc"]), ce_before=a["ce"], ce_after=b["ce"],
                                    delta_ce=b["ce"] - a["ce"], corrected=int(((a["pred"] != y) & (b["pred"] == y)).sum()),
                                    introduced=int(((a["pred"] == y) & (b["pred"] != y)).sum())))
            if arch == "attn640":
                r4_diagnostics(base, sd, cfg, ds, neg, num, post, ref["llm_then_num"], tensors, ablations)
    OUT.mkdir(parents=True, exist_ok=True)
    save("edits", costs, ["cohort", "phase"], ["accepted", "rejected", "invalid", "usd"])
    save("post", changes, ["cohort", "split"], ["corrected", "introduced"])
    save("r4_tensors", tensors, ["cohort", "tensor"], ["seeds_touched"])
    save("r4_attention", ablations, ["cohort", "condition", "split"])
    print(f"Analyzed {2 * len(costs)} rounds across {len(COHORTS)} cohorts. Wrote results to {OUT}")


if __name__ == "__main__":
    main()
