"""Tool-use extension: compare the editor with no tools (pilot), a calculator, and numpy+math.

Same pilot seeds (100-102), same theta_0 and N_G(theta_0), K = 5, same prompt apart from one
"Tool" section. Conditions per seed and editor variant:
  llm_only      T_K(theta_0)
  num_then_llm  T_K(N_G(theta_0))
  llm_then_num  N_G(T_K(theta_0))   (computed here, same AdamW batch order as num_only)
Dev is the primary split (as in the pilot). Test is reported as exploratory (protocol frozen).
Also audits every numpy tool call for prohibited optimisation / search patterns.

usage: python scripts/analyze_tools.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data  # noqa: E402
from src.model import evaluate, metrics, train_adamw  # noqa: E402

P = json.load(open(ROOT / "protocol.json"))
SEEDS, K = P["pilot"]["seeds"], P["pilot"]["K"]
G, LR, WD = P["G"], P["lr"], P["wd"]
VARIANTS = {"none": ROOT / "results/pilot", "calc": ROOT / "results/ext_tools_calc",
            "calcdot": ROOT / "results/ext_tools_calcdot",
            "numpy": ROOT / "results/ext_tools_numpy"}
CURVE = [0, 50, 100, 200, 1000]
AUDIT_RE = re.compile(r"\bgrad|lstsq|pinv|\bsolve\(|minimi[sz]e|argmin|argmax\(\s*scores|best_|"
                      r"for .* in range\(\s*\d{3,}|learning.?rate|\blr\s*=|step.?size", re.I)


def flips(a, b, y):
    ra, rb = a == y, b == y
    return {"corrected": int((~ra & rb).sum()), "introduced": int((ra & ~rb).sum())}


def main():
    d = data.load(include_test=True)
    Xp, yp, fb = d["X_pool"], d["y_pool"], d["feedback_idx"]
    splits = {"feedback": (Xp[fb], yp[fb]), "dev": (d["X_dev"], d["y_dev"]),
              "test": (d["X_test"], d["y_test"])}
    devfn = lambda p: metrics(p, d["X_dev"], d["y_dev"])  # noqa: E731
    res = {}
    for v, root in VARIANTS.items():
        res[v] = {}
        for s in SEEDS:
            sd = root / f"seed{s}"
            ng = dict(np.load(ROOT / f"results/pilot/seed{s}/num_only.npz"))
            out = {}
            for traj in ("llm_from_init", "llm_after_num"):
                recs = [json.load(open(sd / traj / f"round{k:02d}.json")) for k in range(1, K + 1)]
                fin = dict(np.load(sd / traj / f"round{K:02d}_params.npz"))
                calls = []
                for k in range(1, K + 1):
                    f = sd / traj / f"round{k:02d}_toolcalls.jsonl"
                    if f.exists():
                        calls += [json.loads(line) for line in open(f)]
                flagged = [c for c in calls if AUDIT_RE.search(json.dumps(c["args"]))]
                out[traj] = {"final": fin, "recs": recs, "calls": calls, "flagged": flagged}
            llm, n2l = out["llm_from_init"]["final"], out["llm_after_num"]["final"]
            l2n, curve = train_adamw(llm, Xp, yp, G, LR, WD, s, eval_fn=devfn, eval_steps=CURVE)
            conds = {"num_only": ng, "llm_only": llm, "num_then_llm": n2l, "llm_then_num": l2n}
            m = {c: {sp: {k2: float(v2) for k2, v2 in evaluate(p, *splits[sp]).items()
                          if k2 in ("acc", "ce")} for sp in splits} for c, p in conds.items()}
            fl = {sp: flips(evaluate(ng, *splits[sp])["pred"], evaluate(n2l, *splits[sp])["pred"],
                            splits[sp][1]) for sp in splits}
            allrecs = out["llm_from_init"]["recs"] + out["llm_after_num"]["recs"]
            res[v][s] = {
                "metrics": m, "flips_num_then_llm": fl,
                "curve_llm_then_num_dev": {str(st): mm["acc"] for st, mm in curve["curve"]},
                "outcomes": {o: sum(r["outcome"] == o for r in allrecs)
                             for o in ("accepted", "rejected", "invalid")},
                "tool_calls": {t: [r.get("tool_calls", 0) for r in out[t]["recs"]] for t in out},
                "tool_errors": sum(c["is_error"] for t in out for c in out[t]["calls"]),
                "flagged_calls": [{"traj": t, "call": c["call"], "args": c["args"]}
                                  for t in out for c in out[t]["flagged"]],
                "cost_usd": float(sum(r["cost_usd"] or 0 for r in allrecs)),
                "wall_s_per_round": float(np.mean([r["wall_s"] for r in allrecs])),
                "output_tokens_per_round": float(np.mean([r["usage"]["output_tokens"] or 0 for r in allrecs])),
                "fb_ce_trace": {t: [out[t]["recs"][0]["ce_before"]] + [r["ce_after"] for r in out[t]["recs"]]
                                for t in out},
            }
    # ---------------------------------------------------------------- aggregate + tables
    agg = {}
    for v in VARIANTS:
        R = [res[v][s] for s in SEEDS]
        a = {}
        for c in ("num_only", "llm_only", "num_then_llm", "llm_then_num"):
            for sp in ("feedback", "dev", "test"):
                for met in ("acc", "ce"):
                    x = [r["metrics"][c][sp][met] for r in R]
                    a[f"{c}.{sp}.{met}"] = (float(np.mean(x)), float(np.std(x, ddof=1)), x)
        a["outcomes"] = {o: sum(r["outcomes"][o] for r in R) for o in ("accepted", "rejected", "invalid")}
        a["tool_calls_per_round"] = float(np.mean([c for r in R for t in r["tool_calls"].values() for c in t]))
        a["tool_calls_total"] = int(sum(c for r in R for t in r["tool_calls"].values() for c in t))
        a["tool_errors"] = int(sum(r["tool_errors"] for r in R))
        a["flagged_calls"] = int(sum(len(r["flagged_calls"]) for r in R))
        a["cost_usd"] = float(sum(r["cost_usd"] for r in R))
        a["wall_s_per_round"] = float(np.mean([r["wall_s_per_round"] for r in R]))
        a["output_tokens_per_round"] = float(np.mean([r["output_tokens_per_round"] for r in R]))
        for sp in ("feedback", "dev", "test"):
            a[f"flips.{sp}"] = {k2: int(sum(r["flips_num_then_llm"][sp][k2] for r in R))
                                for k2 in ("corrected", "introduced")}
        for st in map(str, CURVE):
            a[f"curve.{st}"] = float(np.mean([r["curve_llm_then_num_dev"][st] for r in R]))
        agg[v] = a
    outdir = ROOT / "results/ext_tools"
    outdir.mkdir(parents=True, exist_ok=True)
    json.dump({"seeds": SEEDS, "K": K, "per_seed": res, "aggregate": agg}, open(outdir / "summary.json", "w"),
              indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    names = {"none": "No tools (pilot)", "calc": "Calculator", "calcdot": "Calculator + dot()", "numpy": "numpy + math"}
    L = ["# Tool-use extension (pilot seeds 100-102, K = 5)", "",
         "Mean over 3 seeds (SD). Dev is primary; test is exploratory.", ""]
    for sp in ("dev", "test", "feedback"):
        L += [f"## Accuracy on {sp}", "", "| Editor | LLM only | Num → LLM | LLM → Num | (Numerical only) |",
              "|---|---|---|---|---|"]
        for v in VARIANTS:
            row = [f"{agg[v][f'{c}.{sp}.acc'][0]:.4f} ({agg[v][f'{c}.{sp}.acc'][1]:.4f})"
                   for c in ("llm_only", "num_then_llm", "llm_then_num", "num_only")]
            L.append(f"| {names[v]} | " + " | ".join(row) + " |")
        L.append("")
    L += ["## Feedback cross-entropy (what the editor optimises)", "",
          "| Editor | LLM only | Num → LLM |", "|---|---|---|"]
    for v in VARIANTS:
        L.append(f"| {names[v]} | {agg[v]['llm_only.feedback.ce'][0]:.4f} | {agg[v]['num_then_llm.feedback.ce'][0]:.4f} |")
    L += ["", "## Num → LLM: examples corrected / introduced vs numerical only (sum over seeds)", "",
          "| Editor | feedback | dev | test |", "|---|---|---|---|"]
    for v in VARIANTS:
        L.append(f"| {names[v]} | " + " | ".join(
            f"+{agg[v][f'flips.{sp}']['corrected']} / −{agg[v][f'flips.{sp}']['introduced']}"
            for sp in ("feedback", "dev", "test")) + " |")
    L += ["", "## LLM → Num early learning (dev acc at AdamW step)", "",
          "| Editor | " + " | ".join(map(str, CURVE)) + " |", "|---" * (len(CURVE) + 1) + "|"]
    for v in VARIANTS:
        L.append(f"| {names[v]} | " + " | ".join(f"{agg[v][f'curve.{c}']:.3f}" for c in CURVE) + " |")
    L += ["", "## Editor behaviour and cost (30 rounds per editor)", "",
          "| Editor | accepted / rejected / invalid | tool calls per round | tool errors | flagged calls | "
          "output tokens per round | wall s per round | cost |", "|---|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        o = agg[v]["outcomes"]
        L.append(f"| {names[v]} | {o['accepted']} / {o['rejected']} / {o['invalid']} | "
                 f"{agg[v]['tool_calls_per_round']:.1f} | {agg[v]['tool_errors']} | {agg[v]['flagged_calls']} | "
                 f"{agg[v]['output_tokens_per_round']:.0f} | {agg[v]['wall_s_per_round']:.0f} | ${agg[v]['cost_usd']:.2f} |")
    L += ["", "## Per-seed dev accuracy", "", "| Editor | seed | LLM only | Num → LLM | LLM → Num |", "|---|---|---|---|---|"]
    for v in VARIANTS:
        for s in SEEDS:
            mm = res[v][s]["metrics"]
            L.append(f"| {names[v]} | {s} | {mm['llm_only']['dev']['acc']:.4f} | "
                     f"{mm['num_then_llm']['dev']['acc']:.4f} | {mm['llm_then_num']['dev']['acc']:.4f} |")
    (outdir / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
