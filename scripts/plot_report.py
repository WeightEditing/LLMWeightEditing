"""Build vector figures from saved results with pdfLaTeX and Ghostscript.

The figures use Helvetica labels at the NeurIPS column width of 5.5 inches.
The manuscript relies on the template's default text and heading fonts.
"""
import json
from pathlib import Path
import subprocess

import matplotlib as mpl
mpl.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS, OUT = ROOT / "results", ROOT / "figures"
INK, GRAY, RULE = "#17171B", "#565860", "#C7CAD0"
BLUE, ROSE = "#526BA6", "#B55270"
TEAL, SOFT = "#2B7A6F", "#E6E7EB"  # LLM editing rounds (Figure 1); R3/R4 separator
EDITORS = {"Gemini": (BLUE, "D"), "Astra": (ROSE, "o"), "Claude": (GRAY, "s")}
mpl.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{helvet}",
    "font.family": "sans-serif", "font.size": 8, "axes.labelsize": 8.5,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .55,
    "axes.axisbelow": True, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": .55, "ytick.major.width": .55,
    "xtick.major.size": 2.7, "ytick.major.size": 2.7,
    "xtick.major.pad": 3, "ytick.major.pad": 3,
})


def save(fig, name):
    """Render Markdown previews from the actual vector figures."""
    OUT.mkdir(exist_ok=True)
    path = OUT / f"paper_{name}.pdf"
    fig.savefig(path, facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)
    subprocess.run(["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=png16m",
                    "-r360", "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
                    f"-sOutputFile={path.with_suffix('.png')}", str(path)], check=True)


def header(fig, x, y, letter, label):
    baseline = y - 7 / (72 * fig.get_figheight())
    fig.text(x, baseline, letter, va="baseline", size=9.5, weight="bold")
    fig.text(x+.036, baseline, label, va="baseline", size=8.5, weight="bold")
    return baseline


def steps(ax):
    ax.set_xlim(-10, 1010)
    ax.set_xticks([0, 200, 400, 600, 800, 1000])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("AdamW updates", labelpad=4)


def design():
    """One fork per starting state; teal arrows are LLM edits and gray arrows AdamW updates."""
    fig = plt.figure(figsize=(5.5, 88/72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 396), ylim=(0, 88), frameon=False)
    ax.set_axis_off()
    top, bot = 66, 26
    ax.text(2, (top+bot)/2, "Initial\nweights $\\theta_s$", va="center", size=8.5, linespacing=1.3)
    ax.plot([52, 62], [(top+bot)/2]*2, lw=.8, color=GRAY, solid_capstyle="butt")
    ax.plot([62, 62], [bot, top], lw=.8, color=GRAY, solid_capstyle="butt")
    ops = {"edit": ("LLM edits", "$K$ rounds", TEAL, "bold"), "train": ("AdamW", "1,000 updates", GRAY, "normal")}
    rows = [(top, "edit", "train", "Edit only", "Edit first", r"$T_K(\theta_s)$", r"$N(T_K(\theta_s))$"),
            (bot, "train", "edit", "Train only", "Edit last", r"$N(\theta_s)$", r"$T_K(N(\theta_s))$")]
    for y, first, second, start, end, f_start, f_end in rows:
        for left, right, op in [(62, 143, first), (218, 307, second)]:
            name, budget, color, weight = ops[op]
            ax.annotate("", (right, y), (left, y), arrowprops=dict(
                arrowstyle="-|>", lw=1.0, color=color, shrinkA=0, shrinkB=0, mutation_scale=9))
            centre = (left+right)/2 + (4 if left == 62 else 0)
            ax.text(centre, y+3.4, name, va="bottom", ha="center", size=8, color=color, weight=weight)
            ax.text(centre, y-3.4, budget, va="top", ha="center", size=6.8, color=GRAY)
        for left, label, formula, fill in [(145, start, f_start, "white"), (309, end, f_end, "#F0F1F4")]:
            ax.add_patch(Rectangle((left, y-10), 71, 20, facecolor=fill, edgecolor=GRAY, lw=.65))
            ax.text(left+35.5, y, label, ha="center", va="center", weight="bold", size=8.5)
            ax.text(left+35.5, y-12.5, formula, ha="center", va="top", size=7.5, color=GRAY)
    save(fig, "design")


def interval(ax, y, editor, mean, low, high, filled=True, bold=False):
    """Open markers flag estimates that did not win on every seed (Figure 2)."""
    color, marker = EDITORS[editor]
    ax.plot([low, high], [y, y], lw=1.2, color=color, solid_capstyle="butt", zorder=2)
    if filled:
        ax.plot(mean, y, marker=marker, ms=5.2, mec="white", mew=.65, color=color, zorder=3)
    else:
        ax.plot(mean, y, marker=marker, ms=4.37, mec=color, mew=1.04, mfc="white", zorder=3)
    ax.text(1.038, y, f"{mean:+.2f}".replace("-", "−"), transform=ax.get_yaxis_transform(),
            ha="left", va="center", size=8, weight="bold" if bold else "normal")


def horizontal(ax, names, xlim, xticks):
    ax.set_ylim(-.55, len(names)-.45)
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_yticks(range(len(names)), names[::-1])
    ax.tick_params(axis="y", length=0, pad=6)
    ax.spines["left"].set_visible(False)
    ax.axvline(0, lw=.8, color="#A6A8AE", zorder=0)


def train_only():
    """Compare each alternative with the identical unedited AdamW baseline.

    Filled markers and bold values won on all eight seeds (the bold entries in Table 2)."""
    pairs = pd.read_csv(RESULTS/"report_pairs/test.csv")
    pairs = pairs[pairs.second == "Num only"].set_index(["rung", "editor", "first"])
    if not pairs.index.is_unique:
        raise ValueError("Expected one Train only comparison per classifier, editor and procedure")
    keys = [(r, e) for r in ("R3", "R4") for e in ("Gemini", "Astra")]
    methods = [("LLM only", "Edit only"), ("LLM → Num", "Edit first"), ("Num → LLM", "Edit last")]
    fig = plt.figure(figsize=(5.5, 1.93))
    for i, (method, title) in enumerate(methods):
        x = .155 + .281*i
        header(fig, x, .97, "abc"[i], title)
        ax = fig.add_axes([x, .26, .199, .56])
        horizontal(ax, [f"{editor}  {rung}" for rung, editor in keys], (-2.8, 4.9), [-2, 0, 2, 4])
        ax.axhline(1.5, color=SOFT, lw=.6, zorder=0)
        if i:
            ax.tick_params(labelleft=False)
        for y, (rung, editor) in enumerate(reversed(keys)):
            d = pairs.loc[rung, editor, method]
            won = bool(d.wins == 8 and d.holm_6 < .05)
            interval(ax, y, editor, d.first_minus_second_pp, d.ci_low_pp, d.ci_high_pp, filled=won, bold=won)
    fig.text(.53, .025, "Test accuracy relative to Train only (percentage points)",
             ha="center", va="bottom", size=8.5)
    save(fig, "train_only")


def continuation():
    df = pd.read_csv(RESULTS/"report_pairs/test.csv")
    df = df[df["first"] == "LLM → Num"].set_index(["rung", "editor", "second"])
    keys = [(r, e) for r in ("R3", "R4") for e in ("Gemini", "Astra")]
    fig = plt.figure(figsize=(5.5, 1.85))
    for i, (other, label) in enumerate([("Num → LLM", "Edit first vs. Edit last"),
                                         ("LLM only", "Edit first vs. Edit only")]):
        header(fig, [.005, .553][i], .968, "ab"[i], label)
        ax = fig.add_axes([[.163, .591][i], .267, .326, .55])
        horizontal(ax, [f"{editor}  {rung}" for rung, editor in keys], (-3.4, 4.55), [-3, -2, -1, 0, 1, 2, 3, 4])
        if i:
            ax.tick_params(labelleft=False)
        for y, (rung, editor) in enumerate(reversed(keys)):
            d = df.loc[rung, editor, other]
            interval(ax, y, editor, d.first_minus_second_pp, d.ci_low_pp, d.ci_high_pp)
    fig.text(.535, .026, "Difference in test accuracy (percentage points)", ha="center", va="bottom", size=8.5)
    save(fig, "continuation")


def class_recall():
    """Per-class recall before and after AdamW, with the change in means and ROC AUC."""
    data = pd.read_csv(RESULTS/"report_decisions/changes.csv").query(
        "editor=='Astra' and rung=='R4' and split=='test'")
    auc = pd.read_csv(RESULTS/"report_decisions/threshold.csv").query("split=='test'")
    auc = auc.pivot(index="seed", columns="method", values="auc")
    if len(auc) != 8 or set(data.seed) != set(auc.index):
        raise ValueError("Expected the same eight Astra R4 seeds in changes.csv and threshold.csv")
    fig = plt.figure(figsize=(5.5, 2.12))
    for i, (subset, title) in enumerate([("positive", "Positive recall"), ("negative", "Negative recall"),
                                          ("all", "Overall accuracy")]):
        baseline = header(fig, [.006, .365, .684][i], .972, "abc"[i], title)
        ax = fig.add_axes([.091 + i*.319, .165, .256, .6])
        vals = data[data.subset == subset][["before_pct", "after_pct"]].to_numpy()
        means = vals.mean(axis=0)
        fig.text([.006, .365, .684][i] + .036, baseline - .095,
                 f"$\\Delta$ {means[1] - means[0]:+.2f} pp".replace("-", "−"), va="baseline", size=7.6, color=GRAY)
        ax.set_xlim(-.42, 1.42)
        ax.set_ylim(48, 87)
        ax.set_xticks([0, 1], ["Edit only", "Edit first"])
        ax.set_yticks([50, 60, 70, 80])
        ax.tick_params(axis="x", length=0, pad=6)
        if i:
            ax.tick_params(axis="y", left=False, labelleft=False)
            ax.spines["left"].set_visible(False)
        else:
            ax.set_ylabel("Test score (%)", labelpad=3)
        for y in (60, 70, 80):
            ax.axhline(y, color="#EBEBEF", lw=.5, zorder=0)
        ax.plot([0, 1], vals.T, color="#DFB8C3", lw=.7, marker="o", ms=2.4, mew=0)
        ax.plot([0, 1], means, color=ROSE, lw=1.7, marker="o", ms=5.3, mec="white", mew=.6, zorder=5)
        for j, value in enumerate(means):
            upper = value >= 69 or i == 2
            offset = vals[:, j].max() if upper else vals[:, j].min()
            ax.annotate(f"{value:.1f}", (j, offset), xytext=(0, 4 if upper else -4), textcoords="offset points",
                        ha="center", va="bottom" if upper else "top", size=8, weight="bold")
        if subset == "all":
            ups = int((auc.edit_first > auc.edit_only).sum())
            ax.text(.5, 57.5, f"ROC AUC {auc.edit_only.mean():.3f} $\\rightarrow$ {auc.edit_first.mean():.3f}\n"
                              f"higher on {ups} of {len(auc)} seeds",
                    ha="center", va="center", size=7.4, color=GRAY, linespacing=1.35)
    save(fig, "recall")


def labels():
    trials = json.loads((RESULTS/"ext_low_data/summary.json").read_text())["configs"]["attn640_neon_k2"]["per_N"]
    baseline = pd.read_csv(RESULTS/"report_stopping/summary.csv").query(
        "rung=='R4' and rule=='fixed_1000'").iloc[0].num2048_pct
    fig = plt.figure(figsize=(5.5, 1.99))
    ax = fig.add_axes([.092, .25, .659, .693])
    steps(ax)
    ax.set_ylim(63.6, 70.6)
    ax.set_yticks([64, 66, 68, 70])
    ax.set_ylabel("Test accuracy (%)", labelpad=3)
    ax.axhline(baseline, lw=.9, color=GRAY, ls=(0, (2, 2)))
    ax.text(1.036, baseline, f"Train only\n{baseline:.2f}%", ha="left", va="center",
            transform=ax.get_yaxis_transform(), color=GRAY, size=8, linespacing=1.2)
    for n, marker, ls in [(2048, "D", "-"), (128, "o", "--")]:
        data = pd.DataFrame([{j["step"]: 100*j["test"]["acc"] for j in s["llm_then_num"]["curve"]}
                             for s in trials[str(n)]["per_seed"].values()])
        mean = data.mean().sort_index()
        ax.plot(mean.index, mean, ls=ls, lw=1.45, marker=marker, ms=4.4,
                mec="white" if n == 2048 else BLUE, mfc=BLUE if n == 2048 else "white",
                mew=.6 if n == 2048 else 1.15, color=BLUE, clip_on=False)
        ax.text(1.036, mean.iloc[-1], f"{n:,} labels\n{mean.iloc[-1]:.2f}%", ha="left", va="center",
                transform=ax.get_yaxis_transform(), size=8, linespacing=1.2)
    ax.plot(0, mean.iloc[0], "o", color=INK, ms=4.2, zorder=5, clip_on=False)
    save(fig, "labels")


def frozen():
    group = pd.read_csv(RESULTS/"report_inference/hypotheses_curves.csv").groupby("step").advantage_pp
    x, y, sd = group.mean().index.to_numpy(), group.mean().to_numpy(), group.std().to_numpy()
    fig = plt.figure(figsize=(5.5, 1.97))
    ax = fig.add_axes([.1, .251, .856, .69])
    steps(ax)
    ax.set_ylim(-2.6, 20.5)
    ax.set_yticks([0, 5, 10, 15])
    ax.set_ylabel("Accuracy gain (pp)", labelpad=5)
    ax.axhline(0, lw=.7, color=RULE)
    ax.fill_between(x, y-sd, y+sd, color="#DFE1E6", lw=0)
    ax.plot(x, y, marker="s", ms=4, mec="white", mew=.55, lw=1.4, color=GRAY)
    for step, xy, align, rel in [(0, (14, 19.4), "left", (0, .5)), (100, (275, 15.8), "left", (.5, .5)),
                                 (1000, (965, 6.0), "right", (.5, .5))]:
        value = group.mean().loc[step]
        label = "Before training" if step == 0 else f"Step {step:,}"
        ax.annotate(f"{label}   +{value:.2f} pp", (step, value), xytext=xy, ha=align, va="center",
                    arrowprops=dict(arrowstyle="-", color=GRAY, lw=.6, shrinkA=3, shrinkB=4, relpos=rel))
    save(fig, "frozen")


def order():
    df = pd.read_csv(RESULTS/"report_by_editor/rungs.csv").query("k==2 and split=='dev'")
    df = df.set_index("cohort").loc[["r2_claude"]+[f"r{i}_gemini" for i in range(1,5)]+["r3_astra","r4_astra"]]
    fig = plt.figure(figsize=(5.5, 2.55))
    ax = fig.add_axes([.18, .211, .711, .737])
    horizontal(ax, [f"{v.editor}  {k[:2].upper()}" for k,v in df.iterrows()], (-1.3, 4.7), range(-1,5))
    for y, row in enumerate(df.iloc[::-1].itertuples()):
        interval(ax, y, row.editor, row.effect_pp, row.low_pp, row.high_pp)
    ax.set_xlabel("Edit first minus Edit last, development accuracy (percentage points)")
    save(fig, "order")


if __name__ == "__main__":
    design()
    train_only()
    continuation()
    class_recall()
    labels()
    frozen()
    order()
