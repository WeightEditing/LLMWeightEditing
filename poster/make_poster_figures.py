"""Figures for the 48 x 36 in poster, drawn from the archived results.

    python3 poster/make_poster_figures.py

writes poster/figures/poster_*.svg (plus .pdf and .png previews) and r4_tensor_shares.json.
Sizes are in poster inches, so each SVG is placed at 96 px per inch on the poster.
"""
import json
import subprocess
from pathlib import Path

import matplotlib as mpl
mpl.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "poster" / "figures"

INK, GRAY, SOFT = "#17171B", "#565860", "#E6E7EB"
BLUE, ROSE = "#526BA6", "#B55270"          # Gemini, Astra
ORANGE, TRAIN = "#EE6A24", "#6A6D75"       # Edit first and Train only in the low-data figure
HILITE = "#FFF1C2"                         # the two headline results
EDITORS = {"Gemini": (BLUE, "D"), "Astra": (ROSE, "o")}
mpl.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{helvet}",
    "font.family": "sans-serif", "font.size": 21, "axes.labelsize": 22,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 1.6, "axes.axisbelow": True,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 1.6, "ytick.major.width": 1.6,
    "xtick.major.size": 7, "ytick.major.size": 7, "xtick.major.pad": 8, "ytick.major.pad": 8,
    "xtick.labelsize": 20, "ytick.labelsize": 20,
})
MINUS = lambda s: s.replace("-", "−")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = OUT / f"{name}.pdf"
    fig.savefig(pdf, facecolor="none", metadata={"CreationDate": None})
    plt.close(fig)
    subprocess.run(["pdftocairo", "-svg", str(pdf), str(pdf.with_suffix(".svg"))], check=True)
    subprocess.run(["pdftoppm", "-png", "-r", "150", "-singlefile", str(pdf), str(pdf.with_suffix(""))], check=True)


KEYS = [(r, e) for r in ("R3", "R4") for e in ("Gemini", "Astra")]
METHODS = [("LLM only", "Edit only"), ("LLM → Num", "Edit first"), ("Num → LLM", "Edit last")]


def interval(ax, y, editor, mean, low, high, filled):
    color, marker = EDITORS[editor]
    ax.plot([low, high], [y, y], lw=3.6, color=color, solid_capstyle="butt", zorder=2)
    if filled:
        ax.plot(mean, y, marker=marker, ms=17, mec="white", mew=1.8, mfc=color, zorder=3)
    else:
        ax.plot(mean, y, marker=marker, ms=14.3, mec=color, mew=2.9, mfc="white", zorder=3)
    ax.text(1.07, y, MINUS(f"{mean:+.2f}"), transform=ax.get_yaxis_transform(), ha="left", va="center",
            size=22, weight="bold" if filled else "normal")


def forest():
    """Gain over Train only. Filled: exact paired sign-flip p < 0.05 (uncorrected), as in the merged report."""
    pairs = pd.read_csv(RESULTS / "report_pairs/test.csv")
    pairs = pairs[pairs.second == "Num only"].set_index(["rung", "editor", "first"])
    assert pairs.index.is_unique
    W, H = 12.6, 4.9
    fig = plt.figure(figsize=(W, H))
    left, axw, step = 2.1, 2.15, 3.55
    headline = {("R3", "Gemini", "LLM → Num"), ("R4", "Astra", "LLM only")}
    for i, (method, title) in enumerate(METHODS):
        x0 = left + step * i
        fig.text(x0 / W, (H - .5) / H, title, size=25, weight="bold", va="baseline")
        ax = fig.add_axes([x0 / W, 1.2 / H, axw / W, (H - 2.05) / H])
        names = [f"{e}  {r}" for r, e in KEYS]
        ax.set_ylim(-.55, len(names) - .45)
        ax.set_xlim(-2.8, 4.9)
        ax.set_xticks([-2, 0, 2, 4])
        ax.set_yticks(range(len(names)), names[::-1])
        ax.tick_params(axis="y", length=0, pad=6, labelsize=22)
        ax.spines["left"].set_visible(False)
        ax.axvline(0, lw=2, color="#A6A8AE", zorder=0)
        ax.axhline(1.5, color=SOFT, lw=1.6, zorder=0)
        if i:
            ax.tick_params(labelleft=False)
        for y, (rung, editor) in enumerate(reversed(KEYS)):
            d = pairs.loc[rung, editor, method]
            if (rung, editor, method) in headline:
                ax.add_patch(Rectangle((-.04, y - .4), 1.5, .8, transform=ax.get_yaxis_transform(),
                                       facecolor=HILITE, edgecolor="none", zorder=0, clip_on=False))
            interval(ax, y, editor, d.first_minus_second_pp, d.ci_low_pp, d.ci_high_pp, filled=bool(d.p_exact < .05))
    fig.text((left + step * 2 + axw) / 2 / W + .02, .1 / H, "Test accuracy minus Train only (percentage points)",
             ha="center", va="baseline", size=22)
    save(fig, "poster_forest")


def mechanism():
    """R3 retention and repair, two groups side by side."""
    shared = pd.read_csv(RESULTS / "report_decisions/shared.csv").query("rung=='R3' and split=='test'").set_index("subset")
    W, H = 12.6, 3.0
    fig = plt.figure(figsize=(W, H))
    groups = [("both_right", "Both right before training", "% still right after AdamW"),
              ("both_wrong", "Both wrong before training", "% fixed by AdamW")]
    for g, (subset, label, note) in enumerate(groups):
        row = shared.loc[subset]
        x0 = 0.05 + g * 6.4
        fig.text(x0 / W, (H - .42) / H, label, size=22, weight="bold", va="baseline")
        fig.text(x0 / W, (H - .82) / H, note, size=18, color=GRAY, va="baseline")
        ax = fig.add_axes([(x0 + 1.25) / W, .1 / H, 4.35 / W, (H - 1.15) / H])
        ax.set_xlim(0, 100)
        ax.set_ylim(-.62, 1.62)
        ax.set_axis_off()
        for k, (editor, value) in enumerate([("Gemini", row.gemini_mean), ("Astra", row.astra_mean)]):
            color = EDITORS[editor][0]
            y = 1 - k
            ax.barh(y, 100, height=.72, color="#F1F1F4", zorder=0)
            ax.barh(y, value, height=.72, color=color, zorder=1)
            ax.text(-2.5, y, editor, ha="right", va="center", size=21, color=color, weight="bold")
            ax.text(value + 2, y, f"{value:.0f}%", ha="left", va="center", size=22, weight="bold")
    save(fig, "poster_mechanism")


def recall():
    data = pd.read_csv(RESULTS / "report_decisions/changes.csv").query("editor=='Astra' and rung=='R4' and split=='test'")
    auc = pd.read_csv(RESULTS / "report_decisions/threshold.csv").query("split=='test'").pivot(index="seed", columns="method", values="auc")
    assert len(auc) == 8 and set(data.seed) == set(auc.index)
    W, H = 12.6, 4.5
    fig = plt.figure(figsize=(W, H))
    lefts = [1.25, 5.05, 8.85]
    for i, (subset, title) in enumerate([("positive", "Positive recall"), ("negative", "Negative recall"), ("all", "Accuracy")]):
        vals = data[data.subset == subset][["before_pct", "after_pct"]].to_numpy()
        means = vals.mean(axis=0)
        fig.text((lefts[i] - .15) / W, (H - .45) / H, title, size=24, weight="bold", va="baseline")
        fig.text((lefts[i] - .15) / W, (H - .88) / H, MINUS(f"{means[1] - means[0]:+.1f} pp"), size=22, weight="bold", va="baseline")
        ax = fig.add_axes([lefts[i] / W, .85 / H, 2.85 / W, (H - 2.05) / H])
        ax.set_xlim(-.45, 1.45)
        ax.set_ylim(47, 89)
        ax.set_xticks([0, 1], ["Edit only", "+ AdamW"])
        ax.set_yticks([50, 60, 70, 80])
        ax.tick_params(axis="x", length=0, pad=10)
        if i:
            ax.tick_params(axis="y", left=False, labelleft=False)
            ax.spines["left"].set_visible(False)
        else:
            ax.set_ylabel("Test score (%)", labelpad=8)
        for y in (60, 70, 80):
            ax.axhline(y, color="#EBEBEF", lw=1.3, zorder=0)
        ax.plot([0, 1], vals.T, color="#DFB8C3", lw=1.8, marker="o", ms=6, mew=0)
        ax.plot([0, 1], means, color=ROSE, lw=4.5, marker="o", ms=15, mec="white", mew=1.8, zorder=5)
        for j, value in enumerate(means):
            upper = value >= 69 or i == 2
            anchor = vals[:, j].max() if upper else vals[:, j].min()
            ax.annotate(f"{value:.1f}", (j, anchor), xytext=(0, 9 if upper else -9), textcoords="offset points",
                        ha="center", va="bottom" if upper else "top", size=22, weight="bold")
        if subset == "all":
            ax.text(.5, 57, f"AUC {auc.edit_only.mean():.3f} $\\rightarrow$ {auc.edit_first.mean():.3f}\n"
                            f"up on {int((auc.edit_first > auc.edit_only).sum())}/{len(auc)} seeds",
                    ha="center", va="center", size=19, linespacing=1.3)
    save(fig, "poster_recall")


def low_data():
    """Section 5.3 without the early-stopped curves: Edit first vs Train only at a fixed 1,000 updates."""
    configs = json.loads((RESULTS / "ext_low_data/summary.json").read_text())["configs"]
    ns = [128, 256, 512, 1024, 2048]
    panels = [("logreg_neon_k2", "R1 linear", "Gemini"), ("mlp_claude_main_k10", "R2 MLP", "Claude, $K=10$"),
              ("deepmlp_neon_k2", "R3 deep MLP", "Gemini"), ("attn640_neon_k2", "R4 attention", "Gemini")]
    W, H = 9.9, 6.8
    fig = plt.figure(figsize=(W, H))
    x = np.arange(len(ns))
    for i, (key, name, editor) in enumerate(panels):
        r, c = divmod(i, 2)
        x0, y0 = 1.05 + c * 4.5, 0.98 + (1 - r) * 2.72
        ax = fig.add_axes([x0 / W, y0 / H, 3.85 / W, 1.78 / H])
        per = configs[key]["per_N"]
        get = lambda k, stat: np.array([100 * per[str(n)]["aggregate"]["fixed_1000"]["test"][k][stat] for n in ns])
        train_m, train_s = get("num_only_acc", "mean"), get("num_only_acc", "sd")
        edit_m, edit_s = get("llm_then_num_acc", "mean"), get("llm_then_num_acc", "sd")
        ax.axhline(train_m[-1], color=TRAIN, ls=(0, (5, 4)), lw=1.8, zorder=1)
        ax.errorbar(x, train_m, yerr=train_s, color=TRAIN, marker="o", ms=10, lw=3, capsize=4, elinewidth=1.6, zorder=3)
        ax.errorbar(x, edit_m, yerr=edit_s, color=ORANGE, marker="s", ms=10, lw=3.4, capsize=4, elinewidth=1.6, zorder=4)
        ax.set_xlim(-.3, 4.3)
        ax.set_ylim(53, 72)
        ax.set_yticks([55, 60, 65, 70])
        ax.set_xticks(x, ["128", "256", "512", "1,024", "2,048"] if r else [""] * 5)
        ax.tick_params(labelsize=17)
        for yv in (55, 60, 65, 70):
            ax.axhline(yv, color="#EBEBEF", lw=1.1, zorder=0)
        if c:
            ax.tick_params(axis="y", labelleft=False)
        fig.text(x0 / W, (y0 + 1.92) / H, name, size=20, weight="bold", va="baseline")
        fig.text((x0 + 3.85) / W, (y0 + 1.92) / H, editor, size=18, color=GRAY, va="baseline", ha="right")
        gap = edit_m[0] - train_m[0]
        ax.text(4.2, 54.0, MINUS(f"{gap:+.1f} pp at $N=128$"), size=18, weight="bold", color=ORANGE, ha="right", va="bottom")
    fig.text(0.18 / W, (0.98 + 2.72 + 0.9) / H, "Test accuracy (%)", rotation=90, size=19, va="center", ha="center")
    fig.text((1.05 + 4.5 + 3.85) / 2 / W + .03, .08 / H, "Labeled training sentences $N$ (1,000 AdamW updates)",
             size=19, ha="center", va="baseline")
    handles = [Line2D([], [], color=ORANGE, marker="s", ms=10, lw=3.4), Line2D([], [], color=TRAIN, marker="o", ms=10, lw=3),
               Line2D([], [], color=TRAIN, ls=(0, (5, 4)), lw=1.8)]
    fig.legend(handles, ["Edit first", "Train only", "Train only, all 2,048 labels"], loc="upper center",
               bbox_to_anchor=(.5, 1.0), ncol=3, frameon=False, fontsize=18, handlelength=2.2, columnspacing=1.4)
    save(fig, "poster_lowdata")


def tensor_shares():
    """Share of entries changed per R4 tensor: Edit first's edits from theta_0 (3 rounds) and Edit last's 2 rounds."""
    tensors = ["E", "pos_emb", "W_Q", "W_K", "W_V", "b1", "W2", "b2"]
    out = {}
    for editor, folder in [("Gemini", "ext_scale_attn640_gemini-4-neon"), ("Astra", "ext_scale_attn640_gpt-6.2-astra_n8")]:
        first, last = {t: [] for t in tensors}, {t: [] for t in tensors}
        for s in range(8):
            sd = RESULTS / folder / f"seed{s}"
            th0, ng = dict(np.load(sd / "theta0.npz")), dict(np.load(sd / "num_only.npz"))
            t3, post = dict(np.load(sd / "llm_from_init/round03_params.npz")), dict(np.load(sd / "llm_after_num/round02_params.npz"))
            for t in tensors:
                first[t].append(100.0 * (np.abs(t3[t] - th0[t]) > 1e-6).mean())
                last[t].append(100.0 * (np.abs(post[t] - ng[t]) > 1e-6).mean())
        out[editor] = {"edit_first": {t: float(np.mean(first[t])) for t in tensors},
                       "edit_last": {t: float(np.mean(last[t])) for t in tensors},
                       "edit_last_seeds_touching": {t: int(sum(v > 0 for v in last[t])) for t in tensors}}
    (OUT / "r4_tensor_shares.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    forest()
    mechanism()
    recall()
    low_data()
    shares = tensor_shares()
    for editor, d in shares.items():
        for phase in ("edit_first", "edit_last"):
            print(editor, phase, {t: round(v, 1) for t, v in d[phase].items()})
        print(editor, "edit_last seeds touching", d["edit_last_seeds_touching"])
