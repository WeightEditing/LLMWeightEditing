"""Tables (markdown) and figures for REPORT.md from summary_dev.json / summary_with_test.json."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def resolve_folder(target: str) -> Path:
    p = Path(target)
    if p.is_dir():
        return p
    if (ROOT / target).is_dir():
        return ROOT / target
    if (ROOT / "results" / target).is_dir():
        return ROOT / "results" / target
    sys.exit(f"target directory not found: {target}")


ap = argparse.ArgumentParser()
ap.add_argument("phase", nargs="?", default="main", help="pilot, main, or folder name/path")
ap.add_argument("--test", action="store_true", help="prefer summary_with_test.json if present")
ap.add_argument("--outdir", type=Path, default=None, help="optional directory for tables.md")
ap.add_argument("--figdir", type=Path, default=None, help="optional directory for figures")
args = ap.parse_args()

out = resolve_folder(args.phase)
tag = out.name
if args.test or tag == "main":
    fn = out / "summary_with_test.json"
    if not fn.exists():
        fn = out / "summary_dev.json"
else:
    fn = out / "summary_dev.json"
    if not fn.exists():
        fn = out / "summary_with_test.json"
S = json.load(open(fn))
FIG = args.figdir or (ROOT / "figures")
FIG.mkdir(parents=True, exist_ok=True)
EVAL = "test" if S["test_evaluated"] else "dev"

# reference palette (dataviz skill), categorical slots in fixed order
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight"})

seeds = [str(s) for s in S["seeds"]]
PS = S["per_seed"]
NAMES = {
    "num_only": "Numerical only  N_G(θ0)",
    "llm_only": "LLM only  T_K(θ0)",
    "num_then_llm": "Numerical → LLM  T_K(N_G(θ0))",
    "llm_then_num": "LLM → numerical  N_G(T_K(θ0))",
    "num_then_perturb": "Numerical → random sparse perturbation",
    "num_continued_wallclock": "Numerical → continued AdamW (wall-clock matched, ≤50k steps)",
    "perturb_only": "Random sparse perturbation only (from θ0)",
    "theta0": "θ0 (untrained)",
}
if "llm_only_matched" in PS[seeds[0]]["metrics"]["dev"]:
    NAMES["llm_only_matched"] = f"LLM only (matched K={S.get('k_matched', S['K'])})"
    NAMES["llm_then_num_matched"] = f"LLM → numerical (matched K={S.get('k_matched', S['K'])})"


def per_seed(split, cond, metric="acc"):
    return np.array([PS[s]["metrics"][split][cond][metric] for s in seeds])


def fmt(x):
    sd = np.std(x, ddof=1) if len(x) > 1 else 0.0
    return f"{np.mean(x):.4f} ± {sd:.4f}"


lines = []
for split in ([EVAL, "dev", "feedback"] if EVAL == "test" else ["dev", "feedback"]):
    lines.append(f"\n### Accuracy / macro-F1 / cross-entropy on **{split}** (mean ± SD over {len(seeds)} seeds)\n")
    lines.append("| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |")
    lines.append("|---|---|---|---|---|")
    for c in NAMES:
        if c not in PS[seeds[0]]["metrics"][split]:
            continue
        a = per_seed(split, c)
        lines.append(f"| {NAMES[c]} | {fmt(a)} | {fmt(per_seed(split, c, 'f1'))} | "
                     f"{fmt(per_seed(split, c, 'ce'))} | {' '.join(f'{x:.3f}' for x in a)} |")

for split in ([EVAL, "dev"] if EVAL == "test" else ["dev"]):
    lines.append(f"\n### Paired differences in accuracy on **{split}** (seed-level; exploratory)\n")
    lines.append("| Difference | mean | 95% t-CI | sign-flip p | +/− seeds | per seed |")
    lines.append("|---|---|---|---|---|---|")
    for k, v in S["aggregate"][split]["paired"].items():
        lines.append(f"| {k} | {v['mean']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | "
                     f"{v['perm_p']:.3f} | {v['n_pos']}/{v['n_neg']} | "
                     f"{' '.join(f'{x:+.3f}' for x in v['values'])} |")

lines.append(f"\n### Corrected vs. newly introduced errors (summed over seeds)\n")
lines.append("| Transition | split | corrected | introduced | net | per seed (corrected/introduced) |")
lines.append("|---|---|---|---|---|---|")
for split in ([EVAL, "feedback"] if EVAL == "test" else ["dev", "feedback"]):
    for tr in ["num_only->num_then_llm", "num_only->num_then_perturb", "num_only->num_continued_wallclock",
               "theta0->llm_only"]:
        f = [PS[s]["flips"][split][tr] for s in seeds]
        lines.append(f"| {tr} | {split} | {sum(x['corrected'] for x in f)} | {sum(x['introduced'] for x in f)} | "
                     f"{sum(x['net'] for x in f):+d} | {' '.join(f'{x['corrected']}/{x['introduced']}' for x in f)} |")

lines.append(f"\n### Compatibility: AdamW continuation of T_K(θ0) at m × lr ({EVAL})\n")
lines.append("| m | acc: LLM-start | acc: random-start | retention of LLM-correct examples | random-start acc on those examples | agreement with T_K(θ0) | rel. param change |")
lines.append("|---|---|---|---|---|---|---|")
for m in ["1", "0.1", "0.01"]:
    r = [PS[s]["retention"][EVAL][f"x{m}"] for s in seeds]
    lines.append(f"| {m} | {fmt(per_seed(EVAL, f'llm_then_num_x{m}'))} | {fmt(per_seed(EVAL, f'num_only_x{m}'))} | "
                 f"{np.mean([x['retained'] for x in r]):.3f} | {np.mean([x['reference'] for x in r]):.3f} | "
                 f"{np.mean([x['pred_agreement_with_src'] for x in r]):.3f} | "
                 f"{np.mean([PS[s]['param_rel_change'][f'x{m}'] for s in seeds]):.3f} |")

lines.append("\n### Cost accounting (per seed, mean)\n")
lines.append("| Item | LLM-only trajectory | Num→LLM trajectory |")
lines.append("|---|---|---|")
for k in ["rounds", "accepted", "rejected", "invalid", "params_changed_accepted", "editor_input_tokens",
          "editor_output_tokens", "editor_thinking_tokens", "editor_cost_usd", "editor_wall_s",
          "target_forward_examples", "backward_steps"]:
    a = np.mean([PS[s]["costs"]["llm_from_init"][k] for s in seeds])
    b = np.mean([PS[s]["costs"]["llm_after_num"][k] for s in seeds])
    lines.append(f"| {k} | {a:,.2f} | {b:,.2f} |")
bs = S.get("batch_size", 64)
k_pert = S.get("k_post", S["K"])
lines.append(f"\nNumerical phase N_G: {S['G']} backward steps, {S['G'] * bs:,} forward examples, "
             f"{np.mean([PS[s]['costs']['num_continued_wallclock']['wall_s'] for s in seeds]) / 50:.3f}s wall per 1k steps on CPU. "
             f"Continued-AdamW control ran {np.mean([PS[s]['costs']['num_continued_wallclock']['steps'] for s in seeds]):,.0f} steps "
             f"(cap binding in {sum(PS[s]['costs']['num_continued_wallclock']['capped'] for s in seeds)}/{len(seeds)} seeds; "
             f"wall-clock budget {np.mean([PS[s]['costs']['num_continued_wallclock']['budget_s'] for s in seeds]):.0f}s). "
             f"Perturbation control accepted {np.mean([PS[s]['costs']['perturb']['accepted'] for s in seeds]):.1f}/{k_pert} candidates on average.")
tot = sum(PS[s]["costs"][t]["editor_cost_usd"] for s in seeds for t in ["llm_from_init", "llm_after_num"])
lines.append(f"Total editor cost for the phase: ${tot:.2f}.")
write_dir = args.outdir or out
write_dir.mkdir(parents=True, exist_ok=True)
(write_dir / "tables.md").write_text("\n".join(lines))
print("\n".join(lines))

# ------------------------------------------------------------------ figures
# F1 accuracy by condition
conds = ["num_only", "llm_only", "num_then_llm", "llm_then_num", "num_then_perturb", "num_continued_wallclock"]
fig, ax = plt.subplots(figsize=(7.5, 3.4))
for i, c in enumerate(conds):
    a = per_seed(EVAL, c)
    ax.scatter(a, np.full(len(a), i) + np.linspace(-0.12, 0.12, len(a)), s=22, color=BLUE, alpha=0.55,
               edgecolor="white", linewidth=0.8, zorder=3)
    ax.plot([a.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2, solid_capstyle="round", zorder=4)
    ax.text(a.mean() + 0.0006, i - 0.22, f"{a.mean():.3f}", ha="left", va="center", fontsize=8, color=INK)
ax.set_yticks(range(len(conds)), [NAMES[c] for c in conds], fontsize=8.5)
ax.invert_yaxis()
ax.set_xlabel(f"{EVAL} accuracy (dots: seeds, bar: mean)")
k_lbl = f"K={S['K']}" if S.get("k_init", S["K"]) == S.get("k_post", S["K"]) else f"K={S['k_init']}/{S['k_post']}"
arch_lbl = f", {S['arch']}" if S.get("arch") and S.get("arch") != "mlp" else ""
ax.set_title(f"Accuracy by condition ({EVAL}, {len(seeds)} seeds, {k_lbl}, G={S['G']}{arch_lbl})", loc="left", fontsize=11)
ax.grid(axis="y", visible=False)
fig.savefig(FIG / f"{tag}_accuracy_by_condition.png")

# F2 early learning curves (dev): LLM->num vs num-only, plus low-lr continuations
fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
for ax, m in zip(axs, ["1", "0.1", "0.01"]):
    for key, col, lab in [("curve_llm_then_num", BLUE, "start: T_K(θ0)"), ("curve_random_start", ORANGE, "start: θ0")]:
        cur = [dict((st, mm["acc"]) for st, mm in PS[s]["curves"]["compat"][m][key]) for s in seeds]
        st = sorted(cur[0])
        Y = np.array([[c[t] for t in st] for c in cur])
        for y in Y:
            ax.plot(st, y, color=col, lw=0.8, alpha=0.25)
        ax.plot(st, Y.mean(0), color=col, lw=2, label=lab)
        ax.text(st[-1] + 15, Y.mean(0)[-1], lab.split(": ")[1], color=INK2, fontsize=8, va="center")
    ax.set_title(f"AdamW at {m} × lr", loc="left", fontsize=10)
    ax.set_xlabel("AdamW steps")
    ax.set_xlim(0, 1180)
axs[0].set_ylabel("dev accuracy")
axs[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle("Learning curves after LLM initialization vs. random start (thin: seeds, thick: mean)",
             x=0.01, ha="left", fontsize=11)
fig.savefig(FIG / f"{tag}_learning_curves.png")

# F3 editing trajectories per round
fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
for ax, split in zip(axs, [EVAL, "feedback"]):
    max_r = 0
    for t, col, lab in [("llm_from_init", BLUE, "T_K(θ0)"), ("llm_after_num", ORANGE, "T_K(N_G(θ0))")]:
        Y = np.array([[m["acc"] for m in PS[s]["rounds"][split][t]] for s in seeds])
        r = np.arange(Y.shape[1])
        max_r = max(max_r, int(r[-1]))
        for y in Y:
            ax.plot(r, y, color=col, lw=0.8, alpha=0.25)
        ax.plot(r, Y.mean(0), color=col, lw=2, marker="o", ms=4, label=lab)
        ax.text(r[-1] + 0.2, Y.mean(0)[-1], lab, color=INK2, fontsize=8, va="center")
    ax.set_xlabel("editing round")
    ax.set_ylabel(f"{split} accuracy")
    ax.set_xlim(-0.3, max_r + 2.6)
    ax.set_title(f"{split} accuracy across editing rounds", loc="left", fontsize=10)
axs[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.savefig(FIG / f"{tag}_editing_rounds.png")

# F4 paired ordering difference
d = S["aggregate"][EVAL]["paired"]["Delta_s = A(num_then_llm) - A(llm_then_num)"]
fig, ax = plt.subplots(figsize=(5.5, 2.2))
ax.axvline(0, color=AXIS, lw=1)
ax.scatter(d["values"], np.zeros(len(d["values"])), s=40, color=BLUE, edgecolor="white", zorder=3)
for x, s in zip(d["values"], seeds):
    ax.text(x, 0.12, f"s{s}", ha="center", fontsize=8, color=INK2)
ax.errorbar([d["mean"]], [-0.35], xerr=[[d["mean"] - d["ci95"][0]], [d["ci95"][1] - d["mean"]]], fmt="o",
            color=INK, ms=5, capsize=3, lw=1.5)
ax.text(d["mean"], -0.62, f"mean {d['mean']:+.4f}, 95% CI [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]",
        ha="center", fontsize=8, color=INK)
ax.set_ylim(-0.85, 0.4)
ax.set_yticks([])
ax.grid(axis="y", visible=False)
ax.set_xlabel(f"Δ_s = A(Num→LLM) − A(LLM→Num)  ({EVAL} accuracy)")
ax.set_title("Ordering difference per seed", loc="left", fontsize=10)
fig.savefig(FIG / f"{tag}_delta.png")
print("figures written to", FIG)
