"""Reproduce the paper figures from archived measurements (offline)."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "figures"
DATA = RESULTS / "report_analysis"
TEAL, RED, BLUE, INK = "#006E68", "#AD4622", "#245898", "#17293C"
mpl.rcParams.update({
    "font.size": 8.2, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .55,
    "axes.edgecolor": "#7E8C96", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .5,
    "ytick.major.width": .5, "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    "legend.frameon": False, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
    "axes.axisbelow": True, "grid.color": "#D9E1E7", "grid.linewidth": .5,
})


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"paper_{name}.{ext}", dpi=330, bbox_inches="tight", pad_inches=.025)
    plt.close(fig)


def frozen():
    runs = list(json.loads((RESULTS / "main/summary_with_test.json").read_text())["per_seed"].values())
    fig, axes = plt.subplots(1, 2, figsize=(5.38, 1.66))
    fig.subplots_adjust(wspace=.35, left=.084, right=.985, top=.8, bottom=.22)
    for ax, labels in zip(axes, [("Edited start", "Random start"), ("Feedback", "Test")]):
        ax.set_ylim(47.8, 80)
        ax.set_yticks([50, 60, 70, 80])
        ax.grid(axis="y")
        for k, (label, color, marker) in enumerate(zip(labels, [TEAL, RED], ["o", "s"])):
            if ax is axes[0]:
                curves = [r["curves"][("llm_then_num", "num_only")[k]] for r in runs]
                x = [t for t, _ in curves[0]]
                y = [[a["acc"] for _, a in c] for c in curves]
            else:
                x = np.arange(11)
                y = [[s["acc"] for s in r["rounds"][label.lower()]["llm_after_num"]] for r in runs]
            y = 100 * np.asarray(y)
            mu, sd = y.mean(axis=0), y.std(axis=0, ddof=1)
            ax.fill_between(x, mu-sd, mu+sd, color=color, alpha=.13, linewidth=0)
            ax.plot(x, mu, color=color, lw=1.4, marker=marker, ms=2.5, label=label)
        ax.legend(ncol=2, bbox_to_anchor=(.5, 1.08), loc="lower center", borderaxespad=0,
                  fontsize=7.7, handlelength=1.3, columnspacing=1, handletextpad=.4)
    axes[0].set_xticks([0, 250, 500, 750, 1000])
    axes[0].set_ylabel("Dev accuracy (%)")
    axes[0].set_xlabel("(a)  AdamW steps")
    axes[1].set_xticks(range(0, 11, 2))
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_xlabel("(b)  Edits after training")
    save(fig, "frozen")


def order():
    seeds = pd.read_csv(DATA / "per_seed.csv").query("k==2 and split=='dev'")
    stats = pd.read_csv(DATA / "contrasts.csv").query(
        "k==2 and split=='dev' and contrast=='init_minus_post'").set_index("cohort")
    ci = pd.read_csv(RESULTS / "report_inference/crossed.csv").query(
        "k==2 and split=='dev' and contrast=='init_minus_post' and resample=='seeds_and_sentences'"
    ).set_index("cohort").loc[stats.index]
    np.testing.assert_allclose(stats["mean"], ci["mean"], atol=1e-12)
    fig, ax = plt.subplots(figsize=(5.38, 2.84))
    fig.subplots_adjust(left=.155, right=.78, top=.86, bottom=.17)
    ax.set_xlim(-1.7, 5.55)
    ax.set_ylim(-.48, 6.55)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.grid(axis="x")
    ax.axvline(0, lw=.85, color=INK)
    rows = list(seeds.cohort.unique())
    labels = [" ".join([w[:2].upper(), w[3:].title()]) for w in rows]
    for i, name in enumerate(rows):
        y = 6-i
        if not i % 2:
            ax.axhspan(y-.48, y+.48, color="#F3F6F8", zorder=-1)
        s = stats.loc[name]
        v = 100 * seeds.loc[seeds.cohort == name, "init_minus_post"].to_numpy()
        ax.scatter(v, y+np.linspace(.04, .32, len(v)), c=BLUE, alpha=.82, s=17,
                   edgecolor="white", linewidth=.25, zorder=4)
        ax.plot(100*ci.loc[name, ["ci_low","ci_high"]].to_numpy(dtype=float), [y-.18]*2,
                c=TEAL, lw=1.4, solid_capstyle="round")
        ax.plot(100*s["mean"], y-.18, "D", color=TEAL, ms=4.6, markeredgecolor="white", mew=.35)
        for x, val in zip((1.105, 1.275), (f'{int(s.wins)}/{int(s.n)}', f'{s.p_holm:.3f}')):
            ax.text(x, y, val, ha="center", va="center", transform=ax.get_yaxis_transform(), fontsize=8)
    for x, val in zip((1.105, 1.275), ("Wins", "Adj. p")):
        ax.text(x, 6.93, val, ha="center", va="center", transform=ax.get_yaxis_transform(),
                fontsize=8, weight="bold")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_yticks(np.arange(6, -1, -1), labels)
    ax.legend(handles=[Line2D([], [], lw=0, marker="o", color=BLUE, ms=3.5, label="One seed"),
                       Line2D([], [], marker="D", color=TEAL, ms=4, label="Mean and 95% bootstrap CI")],
              ncol=2, bbox_to_anchor=(.5, 1), loc="lower center",
              borderaxespad=0, columnspacing=1, handletextpad=.45, fontsize=7.9)
    ax.set_xlabel("Dev accuracy difference (pp), editing first minus last")
    save(fig, "order")


def continuation():
    data = pd.read_csv(DATA / "per_seed.csv").query("k==2 and split=='dev'")
    fig, axes = plt.subplots(1, 2, figsize=(5.35, 1.99), sharey=True)
    fig.subplots_adjust(left=.09, right=.99, bottom=.2, top=.78, wspace=.16)
    for ax, rung, title in zip(axes, ["r3", "r4"], ["(a)  R3 · Two hidden layers", "(b)  R4 · Self-attention"]):
        for editor, color, marker in zip(("Gemini","Astra"), (TEAL, RED), ("o", "s")):
            sel = data[data.cohort == f"{rung}_{editor.lower()}"]
            vals = sel[["llm_only", "init_step100", "llm_then_num"]].to_numpy()*100
            ax.plot(vals.T, color=color, lw=.45, alpha=.28)
            ax.plot(vals.mean(axis=0), color=color, lw=1.65, ms=4, marker=marker, label=editor)
        ref = 100*sel["num_only"].mean()
        ax.axhline(ref, ls=(0, (3, 3)), color=INK, lw=.9, label="AdamW only, step 1,000")
        ax.set_xticks([0, 1, 2], ["After edits", "100", "1,000"])
        ax.set_xlim(-.15, 2.15)
        ax.set_yticks(range(64, 75, 2))
        ax.grid(axis="y")
        ax.set_title(title, pad=5, fontsize=8.35)
    axes[0].set_ylabel("Dev accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, bbox_to_anchor=(.54, 1.105),
               loc="upper center", columnspacing=1.4, handletextpad=.55, fontsize=8)
    save(fig, "continuation")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    frozen()
    order()
    continuation()
