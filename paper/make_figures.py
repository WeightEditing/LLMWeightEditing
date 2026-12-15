"""Generate clean 300-DPI figures for paper/report_merged.tex in paper/figures/."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "paper" / "figures"

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
YELLOW = "#f2a600"
PURPLE = "#7c5cbf"
RED = "#d63031"
ROSE = "#b55270"
SLATE = "#636e72"
INK = "#191919"
INK2 = "#555555"
GRID = "#e7e7e7"
AXIS = "#b8b8b8"

plt.rcParams.update({
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})


def load_json(rel: str) -> dict:
    with open(RESULTS / rel, "r", encoding="utf-8") as f:
        return json.load(f)


def mean_sd(vals) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    return float(np.mean(arr)), (float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0)


# 1. Compact Protocol Diagram (adapted from scripts/plot_report.py)
def make_protocol_diagram() -> Path:
    fig = plt.figure(figsize=(6.8, 1.48))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], xlim=(0, 410), ylim=(0, 92), frameon=False)
    ax.set_axis_off()
    ax.grid(False)
    top, bot = 67, 27
    ax.text(4, (top + bot) / 2, "Initial\nweights $\\theta_0$", va="center", size=8.5, linespacing=1.3, color=INK)
    ax.plot([56, 66], [(top + bot) / 2] * 2, lw=1.0, color=SLATE, solid_capstyle="butt")
    ax.plot([66, 66], [bot, top], lw=1.0, color=SLATE, solid_capstyle="butt")
    ops = {
        "edit": ("LLM edits", "$K$ rounds ($T_K$)", BLUE, "bold"),
        "train": ("AdamW", "1,000 updates ($N_G$)", SLATE, "normal"),
    }
    rows = [
        (top, "edit", "train", "Edit only", "Edit first", r"$T_K(\theta_0)$", r"$N_G(T_K(\theta_0))$"),
        (bot, "train", "edit", "Train only", "Edit last", r"$N_G(\theta_0)$", r"$T_K(N_G(\theta_0))$"),
    ]
    for y, first, second, start, end, f_start, f_end in rows:
        for left, right, op in [(66, 150, first), (226, 318, second)]:
            name, budget, color, weight = ops[op]
            ax.annotate("", (right, y), (left, y), arrowprops=dict(
                arrowstyle="-|>", lw=1.1, color=color, shrinkA=0, shrinkB=0, mutation_scale=10))
            centre = (left + right) / 2 + (3 if left == 66 else 0)
            ax.text(centre, y + 3.6, name, va="bottom", ha="center", size=8.2, color=color, weight=weight)
            ax.text(centre, y - 3.6, budget, va="top", ha="center", size=7.0, color=INK2)
        for left, label, formula, fill in [(152, start, f_start, "white"), (320, end, f_end, "#f2f5fa")]:
            ax.add_patch(Rectangle((left, y - 10), 74, 20, facecolor=fill, edgecolor=SLATE, lw=0.8))
            ax.text(left + 37, y, label, ha="center", va="center", weight="bold", size=8.3, color=INK)
            ax.text(left + 37, y - 12.5, formula, ha="center", va="top", size=7.4, color=INK2)
    out = OUT / "protocol_design.png"
    fig.savefig(out, pad_inches=0.04)
    plt.close(fig)
    return out


# 2. Unified Scaling Ladder (including Astra R3 & R4)
def make_scaling_ladder() -> Path:
    means_df = pd.read_csv(RESULTS / "report_analysis/means.csv")
    edits_df = pd.read_csv(RESULTS / "report_diagnostics/edits.csv")

    specs = [
        ("r1_gemini", "R1 Gemini", "R1\nlogreg\nNeon", False),
        ("r2_claude", "R2 Claude", "R2a\nmlp\nClaude", True),
        ("r2_gemini", "R2 Gemini", "R2b\nmlp\nNeon", False),
        ("r3_gemini", "R3 Gemini", "R3\ndeepmlp\nNeon", False),
        ("r3_astra", "R3 Astra", "R3\ndeepmlp\nAstra", False),
        ("r4_gemini", "R4 Gemini", "R4\nattn640\nNeon", False),
        ("r4_astra", "R4 Astra", "R4\nattn640\nAstra", False),
    ]
    labels_dev = [s[2] for s in specs]
    labels_test = [s[2] for s in specs]

    conds = ["num_only", "llm_only", "llm_then_num", "num_then_llm"]
    cond_names = {
        "num_only": "Train only $N_G(\\theta_0)$",
        "llm_only": "Edit only $T_2(\\theta_0)$",
        "llm_then_num": "Edit first $N_G(T_2(\\theta_0))$",
        "num_then_llm": "Edit last $T_2(N_G(\\theta_0))$",
    }
    cond_colors = {
        "num_only": SLATE,
        "llm_only": YELLOW,
        "llm_then_num": BLUE,
        "num_then_llm": ORANGE,
    }

    dev_m, dev_s = {c: [] for c in conds}, {c: [] for c in conds}
    tst_m, tst_s = {c: [] for c in conds}, {c: [] for c in conds}
    s100_num_m, s100_num_s, s100_l2n_m, s100_l2n_s = [], [], [], []
    cost_tot_m, cost_tot_s, cost_rd_m = [], [], []

    for cohort, ed_cohort, _, _ in specs:
        d_row = means_df[(means_df.cohort == cohort) & (means_df.k == 2) & (means_df.split == "dev")].iloc[0]
        t_row = means_df[(means_df.cohort == cohort) & (means_df.k == 2) & (means_df.split == "test")].iloc[0]
        for c in conds:
            dev_m[c].append(float(d_row[c]))
            dev_s[c].append(float(d_row[f"{c}_sd"]))
            tst_m[c].append(float(t_row[c]))
            tst_s[c].append(float(t_row[f"{c}_sd"]))
        s100_num_m.append(float(d_row["num_step100"]))
        s100_num_s.append(float(d_row["num_step100_sd"]))
        s100_l2n_m.append(float(d_row["init_step100"]))
        s100_l2n_s.append(float(d_row["init_step100_sd"]))

        e_row = edits_df[(edits_df.cohort == ed_cohort) & (edits_df.phase == "init")].iloc[0]
        cost_tot_m.append(float(e_row["usd_per_seed_mean"]))
        cost_tot_s.append(float(e_row["usd_per_seed_std"]))
        cost_rd_m.append(float(e_row["usd_per_seed_mean"]) / 2.0)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 7.6))
    fig.subplots_adjust(hspace=0.44, wspace=0.20)
    x = np.arange(len(specs))
    w = 0.19
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * w

    # (a) Dev
    ax = axes[0, 0]
    for i, c in enumerate(conds):
        bars = ax.bar(x + offsets[i], dev_m[c], width=w, yerr=dev_s[c], color=cond_colors[c],
                      alpha=0.90, capsize=2.2, error_kw={"lw": 0.9, "ecolor": INK2}, label=cond_names[c], zorder=3)
        if c == "llm_then_num":
            for b, m, sd in zip(bars, dev_m[c], dev_s[c]):
                ax.text(b.get_x() + b.get_width() / 2, m + sd + 0.004, f"{m:.3f}",
                        ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_dev, fontsize=7.6)
    ax.set_ylim(0.52, 0.775)
    ax.set_ylabel("Dev Accuracy (n = 872)")
    ax.set_title("(a) Primary Dev Accuracy at Matched K = 2", loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.5, loc="upper left", ncol=2)

    # (b) Test / test*
    ax = axes[0, 1]
    for i, c in enumerate(conds):
        bars = ax.bar(x + offsets[i], tst_m[c], width=w, yerr=tst_s[c], color=cond_colors[c],
                      alpha=0.90, capsize=2.2, error_kw={"lw": 0.9, "ecolor": INK2}, zorder=3)
        if c == "llm_then_num":
            for idx_b, (b, m, sd) in enumerate(zip(bars, tst_m[c], tst_s[c])):
                bump = 0.011 if idx_b == 4 else 0.005
                ax.text(b.get_x() + b.get_width() / 2, m + sd + bump, f"{m:.3f}",
                        ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=BLUE)
    ax.axvspan(0.5, 1.5, color="#f4f8fd", zorder=0)
    ax.text(1.0, 0.768, "frozen", ha="center", va="top", fontsize=7.3, color=INK2, style="italic")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_test, fontsize=7.3)
    ax.set_ylim(0.52, 0.775)
    ax.set_ylabel("Test / Exploratory Test* Accuracy (n = 1,821)")
    ax.set_title("(b) Frozen Test (R2a) & Exploratory Test* at Matched K = 2", loc="left")

    # (c) Step-100 acceleration
    ax = axes[1, 0]
    w2 = 0.34
    ax.bar(x - w2 / 2, s100_num_m, width=w2, yerr=s100_num_s, color=SLATE, alpha=0.88,
           capsize=2.5, error_kw={"lw": 0.9, "ecolor": INK2}, label="Train only @ step 100", zorder=3)
    bars_l2n = ax.bar(x + w2 / 2, s100_l2n_m, width=w2, yerr=s100_l2n_s, color=AQUA, alpha=0.90,
                      capsize=2.5, error_kw={"lw": 0.9, "ecolor": INK2}, label="Edit first @ step 100 (K=2)", zorder=3)
    for b, mn, ml, sl in zip(bars_l2n, s100_num_m, s100_l2n_m, s100_l2n_s):
        gp = (ml - mn) * 100
        ax.text(b.get_x() + b.get_width() / 2, ml + sl + 0.005, f"{ml:.3f}\n(+{gp:.1f} pp)",
                ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#007f66")
    ax.axhline(0.50, color=AXIS, ls=":", lw=1.0, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_dev, fontsize=7.6)
    ax.set_ylim(0.46, 0.775)
    ax.set_ylabel("Step-100 Dev Accuracy")
    ax.set_title("(c) Early-Learning Acceleration at Step 100 (Matched K = 2)", loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.8, loc="upper left")

    # (d) K=2 Init USD cost
    ax = axes[1, 1]
    c_cols = [
        BLUE if "Neon" in lbl else (PURPLE if "Claude" in lbl else ROSE)
        for lbl in labels_dev
    ]
    bars_c = ax.bar(x, cost_tot_m, width=0.52, yerr=cost_tot_s, color=c_cols, alpha=0.88,
                    capsize=3.0, error_kw={"lw": 0.9, "ecolor": INK2}, zorder=3)
    for b, mt, st, mr in zip(bars_c, cost_tot_m, cost_tot_s, cost_rd_m):
        ax.text(b.get_x() + b.get_width() / 2, mt + st + 0.018, f"${mt:.2f}\n(${mr:.2f}/rd)",
                ha="center", va="bottom", fontsize=7.1, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_dev, fontsize=7.6)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("K = 2 Initialization Cost (USD)")
    ax.set_title("(d) Editor Initialization Spend (K = 2 Rounds, Mean $\\pm$ SD)", loc="left")
    handles_d = [
        Patch(facecolor=BLUE, alpha=0.88, label="Gemini 4 Neon"),
        Patch(facecolor=PURPLE, alpha=0.88, label="Claude Opus 5.5"),
        Patch(facecolor=ROSE, alpha=0.88, label="GPT-6.2 Astra"),
    ]
    ax.legend(handles=handles_d, frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6, loc="upper left")

    fig.suptitle(
        "Complexity Scaling Ladder Across Rungs 1 to 4 (514 to 5,538 Parameters, Matched K = 2)",
        fontsize=12.0, fontweight="bold", y=0.97, color=INK,
    )
    out = OUT / "ext_scaling_ladder.png"
    fig.savefig(out, pad_inches=0.14)
    plt.close(fig)
    return out


# 3. Astra R4 Recall Shift (matching REPORT.pdf Figure 3 in standard Agg matplotlib)
def make_astra_r4_recall() -> Path:
    data = pd.read_csv(RESULTS / "report_decisions/changes.csv").query(
        "editor=='Astra' and rung=='R4' and split=='test'")
    auc = pd.read_csv(RESULTS / "report_decisions/threshold.csv").query("split=='test'")
    auc = auc.pivot(index="seed", columns="method", values="auc")

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), sharey=True)
    fig.subplots_adjust(wspace=0.14)
    titles = [
        ("positive", "(a) Positive recall"),
        ("negative", "(b) Negative recall"),
        ("all", "(c) Overall accuracy"),
    ]
    for i, (subset, title) in enumerate(titles):
        ax = axes[i]
        vals = data[data.subset == subset][["before_pct", "after_pct"]].to_numpy()
        means = vals.mean(axis=0)
        ax.plot([0, 1], vals.T, color="#dfb8c3", lw=0.9, marker="o", ms=3.0, mew=0, zorder=2)
        ax.plot([0, 1], means, color=ROSE, lw=2.2, marker="o", ms=6.2, mec="white", mew=0.8, zorder=4)
        for j, val in enumerate(means):
            upper = val >= 69 or i == 2
            anchor = vals[:, j].max() if upper else vals[:, j].min()
            ax.annotate(f"{val:.1f}%", (j, anchor), xytext=(0, 5 if upper else -6),
                        textcoords="offset points", ha="center",
                        va="bottom" if upper else "top", fontsize=8.5, fontweight="bold", color=INK)
        ax.set_xlim(-0.38, 1.38)
        ax.set_ylim(47, 89)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Edit only", "Edit first"], fontsize=8.8)
        ax.set_yticks([50, 60, 70, 80])
        delta_pp = means[1] - means[0]
        ax.set_title(f"{title}\n($\\Delta = {delta_pp:+.2f}$ pp)", loc="left", fontsize=9.5)
        if i == 0:
            ax.set_ylabel("Test* score (%)", fontsize=9.0)
        if subset == "all":
            ups = int((auc.edit_first > auc.edit_only).sum())
            ax.text(0.5, 55.5,
                    f"ROC AUC {auc.edit_only.mean():.3f} $\\rightarrow$ {auc.edit_first.mean():.3f}\nhigher on {ups}/{len(auc)} seeds",
                    ha="center", va="center", fontsize=8.0, color=INK2,
                    bbox=dict(boxstyle="round,pad=0.25", fc="#fafafa", ec=GRID, lw=0.8))
    out = OUT / "astra_r4_recall.png"
    fig.savefig(out, pad_inches=0.08)
    plt.close(fig)
    return out


# 4. R4 Per-Tensor Write-vs-Read Asymmetry (Gemini + Astra, clean b2 labels)
def make_r4_tensor_asymmetry() -> Path:
    tensors = ["E", "pos_emb", "W_Q", "W_K", "W_V", "b1", "W2", "b2"]
    sizes = {"E": 5128, "pos_emb": 192, "W_Q": 64, "W_K": 64, "W_V": 64, "b1": 8, "W2": 16, "b2": 2}

    def collect_editor(folder: str, use_saved_l2n: bool):
        data = {k: {t: [] for t in tensors} for k in ("init_k3", "l2n_k2", "post_k2")}
        for s in range(8):
            sd = RESULTS / folder / f"seed{s}"
            th0 = dict(np.load(sd / "theta0.npz"))
            ng = dict(np.load(sd / "num_only.npz"))
            t2 = dict(np.load(sd / "llm_from_init/round02_params.npz"))
            t3 = dict(np.load(sd / "llm_from_init/round03_params.npz"))
            post = dict(np.load(sd / "llm_after_num/round02_params.npz"))
            if use_saved_l2n:
                l2n = dict(np.load(sd / "llm_then_num/round02_params.npz"))
            else:
                sys.path.insert(0, str(ROOT))
                from src.model import train_adamw
                from src import data as sst_data
                from scripts.ext_random_baselines import prepare_datasets
                if not hasattr(collect_editor, "_ds4"):
                    d_raw = sst_data.load(include_test=True)
                    collect_editor._ds4 = prepare_datasets(d_raw)["attn640"]
                    collect_editor._cfg4 = load_json(f"{folder}/config.json")
                ds4, cfg4 = collect_editor._ds4, collect_editor._cfg4
                l2n, _ = train_adamw(t2, ds4["Xp"], ds4["yp"], cfg4["G"], cfg4["lr"], cfg4["wd"],
                                     s, batch_size=cfg4["batch_size"], M=ds4["Mp"], arch="attn640")
            for k, (a, b) in [("init_k3", (th0, t3)), ("l2n_k2", (t2, l2n)), ("post_k2", (ng, post))]:
                for t in tensors:
                    data[k][t].append(100.0 * (np.abs(b[t] - a[t]) > 1e-6).sum() / sizes[t])
        return {k: {t: mean_sd(data[k][t]) for t in tensors} for k in data}

    gem = collect_editor("ext_scale_attn640_gemini-4-neon", use_saved_l2n=False)
    ast = collect_editor("ext_scale_attn640_gpt-6.2-astra_n8", use_saved_l2n=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7), sharey=True)
    fig.subplots_adjust(wspace=0.10, top=0.80)
    x = np.arange(len(tensors))
    w = 0.25
    offsets = np.array([-1.10, 0.0, 1.10]) * w
    transitions = [
        ("init_k3", "Edit init ($T_3(\\theta_0) - \\theta_0$)", BLUE),
        ("l2n_k2", "AdamW after Edit ($N_G(T_2) - T_2$)", SLATE),
        ("post_k2", "Edit last ($T_2(N_G) - N_G$)", ORANGE),
    ]

    panels = [
        (axes[0], gem, "(a) Gemini 4 Neon (8 seeds)", "pos_emb in 2/8 seeds (25.0%)"),
        (axes[1], ast, "(b) GPT-6.2 Astra (8 seeds)", "pos_emb in 4/8 seeds (29.7%)"),
    ]
    for ax, td, title, pos_note in panels:
        for i, (key, label, color) in enumerate(transitions):
            pcts = [td[key][t][0] for t in tensors]
            sds = [td[key][t][1] for t in tensors]
            bars = ax.bar(x + offsets[i], pcts, width=w, yerr=sds, color=color, alpha=0.90,
                          capsize=2.0, error_kw={"lw": 0.85, "ecolor": INK2}, label=label, zorder=3)
            for t_name, b, m, sd in zip(tensors, bars, pcts, sds):
                # Cleanly stagger b2 labels so they never overlap
                if t_name == "b2":
                    extra = {0: 1.5, 1: 11.0, 2: 20.5}[i]
                    y_txt = min(m + sd, 102.0) + extra
                else:
                    y_txt = (m + sd + 1.8) if m > 0 else 1.8
                lbl = "100%" if m >= 99.95 else f"{m:.0f}%" if m >= 10 else f"{m:.1f}%"
                ax.text(b.get_x() + b.get_width() / 2, y_txt, lbl,
                        ha="center", va="bottom", fontsize=6.4, fontweight="bold",
                        color=color if color != SLATE else INK2)
        ax.axvspan(1.55, 5.45, color="#fff5ee", alpha=0.65, zorder=0)
        ax.text(3.5, 134.0,
                f"0.0% edited in Edit last across all 16 rounds (8/8 seeds)\non $W_Q, W_K, W_V, b_1$ ({pos_note})",
                ha="center", va="top", fontsize=7.6, fontweight="bold", color="#b84a10",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=ORANGE, lw=0.85, alpha=0.95), zorder=5)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{t}\n({sizes[t]:,})" for t in tensors], fontsize=8.0)
        ax.set_ylim(0, 140)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.set_title(title, loc="left", fontsize=10.2)

    axes[0].set_ylabel(r"Parameters Modified ($|\Delta| > 10^{-6}$, %)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.92),
               ncol=3, frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.4)
    fig.suptitle(
        "R4 (attn640) Write-vs-Read Asymmetry Across All 8 Tensors (5,538 Params, Seeds 0–7)",
        fontsize=11.8, fontweight="bold", y=0.98, color=INK,
    )
    out = OUT / "ext_attn_tensor_asymmetry.png"
    fig.savefig(out, pad_inches=0.14)
    plt.close(fig)
    return out


# 5. 50-Seed Random Baselines & Feature Permutation Control (2 compact panels, incl. Astra R3/R4)
def make_random_baselines() -> Path:
    rb = load_json("ext_random_baselines/summary.json")
    rb_astra = load_json("ext_random_baselines/astra_r3_r4.json")
    specs = [
        ("logreg_neon_k2", rb, "R1 logreg (Neon K=2)"),
        ("mlp_claude_k2", rb, "R2a mlp (Claude K=2)"),
        ("mlp_neon_k2", rb, "R2b mlp (Neon K=2)"),
        ("deepmlp_neon_k2", rb, "R3 deepmlp (Neon K=2)"),
        ("deepmlp_astra_k2", rb_astra, "R3 deepmlp (Astra K=2)"),
        ("attn640_neon_k2", rb, "R4 attn640 (Neon K=2)"),
        ("attn640_astra_k2", rb_astra, "R4 attn640 (Astra K=2)"),
    ]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.4, 3.7), sharey=True,
                                     gridspec_kw={"width_ratios": [1.34, 1.0], "wspace": 0.14})
    fig.subplots_adjust(top=0.79)
    y = np.arange(len(specs))[::-1]

    for idx, (rk, src, label) in enumerate(specs):
        yi = y[idx]
        r = src["rungs"][rk]
        arch = rk.split("_")[0]
        vals = np.array([v["dev_acc"] for v in rb["random_50_seeds"][arch]["per_seed"].values()]) * 100.0
        d_mean = rb["random_50_seeds"][arch]["summary"]["dev_acc"]["mean"] * 100.0
        d_sd = rb["random_50_seeds"][arch]["summary"]["dev_acc"]["sd"] * 100.0
        b50 = rb["best_of_m"][arch]["50"]["criteria"]["feedback_ce"]["dev_acc"]["mean"] * 100.0

        l2n = r["aggregate"]["llm_then_num"]["dev_acc"]["mean"] * 100.0
        pct = r["vs_50_seed_dist"]["dev"]["empirical_pct_le"]
        z = r["vs_50_seed_dist"]["dev"]["z_score"]
        perm_drop = -r["aggregate"]["gap_llm_minus_perm"]["dev_acc"]["mean"] * 100.0
        perm_sd = r["aggregate"]["gap_llm_minus_perm"]["dev_acc"]["sd"] * 100.0

        is_astra = "Astra" in label
        dot_col = ROSE if is_astra else BLUE

        vmin, vmax = vals.min() - d_mean, vals.max() - d_mean
        ax_a.plot([vmin, vmax], [yi, yi], color="#c9cdd4", lw=2.2, solid_capstyle="round", zorder=2,
                  label="50-seed Train only [min, max]" if idx == 0 else None)
        ax_a.plot([-d_sd, d_sd], [yi, yi], color=SLATE, lw=5.2, solid_capstyle="butt", zorder=3,
                  label="50-seed mean $\\pm$ 1 SD" if idx == 0 else None)
        ax_a.plot(b50 - d_mean, yi, marker="s", ms=5.2, ls="None", color=YELLOW, mec=INK, mew=0.5, zorder=4,
                  label="Best-of-50 (fb CE)" if idx == 0 else None)
        ax_a.plot(l2n - d_mean, yi, marker="D", ms=6.2, ls="None", color=dot_col, mec="white", mew=0.7, zorder=5,
                  label="Edit first (Claude/Neon)" if idx == 0 else ("Edit first (Astra)" if idx == 4 else None))
        txt_x = max(l2n - d_mean, vmax) + 0.26 if idx == 4 else l2n - d_mean + 0.28
        ax_a.text(txt_x, yi, f"{l2n - d_mean:+.2f} pp ({pct:.0f}th, {z:+.1f} SD)",
                  va="center", ha="left", fontsize=7.2, fontweight="bold", color=dot_col)

        ax_b.barh(yi, perm_drop, height=0.52, xerr=perm_sd, color=dot_col, alpha=0.82,
                  capsize=2.3, error_kw={"lw": 0.85, "ecolor": INK2}, zorder=3)
        ax_b.text(perm_drop - perm_sd - 0.35, yi, f"{perm_drop:.1f} pp",
                  va="center", ha="right", fontsize=7.4, fontweight="bold", color=dot_col)

    ax_a.axvline(0.0, color=INK2, ls=":", lw=1.1, zorder=1)
    ax_a.set_xlim(-4.0, 8.6)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([lbl for _, _, lbl in specs], fontsize=8.3)
    ax_a.set_xlabel("Dev Accuracy Relative to 50-Seed Mean (pp)")
    ax_a.set_title("(a) Edit First vs. 50 Random Starts & Best-of-50", loc="left", fontsize=9.8)

    ax_b.axvline(0.0, color=INK2, ls="-", lw=1.0, zorder=2)
    ax_b.set_xlim(-22.5, 1.5)
    ax_b.set_xlabel("Perm $\\rightarrow$ Num minus Edit First (pp)")
    ax_b.set_title("(b) Collapse Under Feature Permutation", loc="left", fontsize=9.8)
    ax_b.tick_params(axis="y", length=0)

    h, l = ax_a.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=5,
               frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.5)
    fig.suptitle(
        "Edit First vs. 50 Random Starts, Best-of-50, and Feature-Permutation Controls (Dev, n = 872)",
        fontsize=10.8, fontweight="bold", y=0.99, color=INK,
    )
    out = OUT / "ext_random_baselines.png"
    fig.savefig(out, pad_inches=0.10)
    plt.close(fig)
    return out


# 6. Low-Data Sample Efficiency (both compact 1x4 main strip and full 2x3 appendix)
def make_low_data_figures() -> list[Path]:
    low_data = load_json("ext_low_data/summary.json")
    ns = [128, 256, 512, 1024, 2048]
    xpos = np.arange(len(ns))
    configs_4 = [
        ("logreg_neon_k2", "R1: logreg (Neon K=2)"),
        ("mlp_claude_main_k10", "R2: mlp (Claude K=10)"),
        ("deepmlp_neon_k2", "R3: deepmlp (Neon K=2)"),
        ("attn640_neon_k2", "R4: attn640 (Neon K=2)"),
    ]
    configs_5 = [
        ("logreg_neon_k2", "(a) R1: logreg (Neon K=2)"),
        ("mlp_claude_main_k10", "(b) R2a: mlp (Claude K=10)"),
        ("mlp_neon_pilot_k2", "(c) R2b: mlp (Neon K=2)"),
        ("deepmlp_neon_k2", "(d) R3: deepmlp (Neon K=2)"),
        ("attn640_neon_k2", "(e) R4: attn640 (Neon K=2)"),
    ]

    def draw_panel(ax, cfg_key: str, title: str, show_y: bool, show_x: bool):
        per_n = low_data["configs"][cfg_key]["per_N"]
        num_fix_m = [per_n[str(n)]["aggregate"]["fixed_1000"]["dev"]["num_only_acc"]["mean"] for n in ns]
        num_fix_s = [per_n[str(n)]["aggregate"]["fixed_1000"]["dev"]["num_only_acc"]["sd"] for n in ns]
        l2n_fix_m = [per_n[str(n)]["aggregate"]["fixed_1000"]["dev"]["llm_then_num_acc"]["mean"] for n in ns]
        l2n_fix_s = [per_n[str(n)]["aggregate"]["fixed_1000"]["dev"]["llm_then_num_acc"]["sd"] for n in ns]
        num_bce_m = [per_n[str(n)]["aggregate"]["best_dev_ce"]["dev"]["num_only_acc"]["mean"] for n in ns]
        l2n_bce_m = [per_n[str(n)]["aggregate"]["best_dev_ce"]["dev"]["llm_then_num_acc"]["mean"] for n in ns]
        l2n_bce_s = [per_n[str(n)]["aggregate"]["best_dev_ce"]["dev"]["llm_then_num_acc"]["sd"] for n in ns]

        ref = num_fix_m[-1]
        ax.axhline(ref, color=SLATE, ls="--", lw=1.3, alpha=0.85, zorder=1)
        ax.text(0.97, 0.05, f"N=2,048 Train: {ref:.3f}", transform=ax.transAxes,
                fontsize=7.2, color=SLATE, fontweight="bold", va="bottom", ha="right",
                bbox=dict(boxstyle="round,pad=0.18", fc="#f7f7f7", ec=GRID, lw=0.7, alpha=0.95))
        ax.errorbar(xpos, num_fix_m, yerr=num_fix_s, color=SLATE, marker="o", ms=4.5, lw=1.7,
                    capsize=2.2, label="Train only (G=1,000)", zorder=3)
        ax.plot(xpos, num_bce_m, color=SLATE, marker="^", ms=4.0, lw=1.2, ls=":",
                label="Train only (best dev CE)", zorder=3)
        ax.errorbar(xpos, l2n_fix_m, yerr=l2n_fix_s, color=ORANGE, marker="s", ms=4.5, lw=1.8,
                    capsize=2.2, label="Edit first (G=1,000)", zorder=4)
        ax.errorbar(xpos, l2n_bce_m, yerr=l2n_bce_s, color=BLUE, marker="D", ms=4.8, lw=2.0,
                    capsize=2.2, label="Edit first (best dev CE)", zorder=5)
        ax.set_xticks(xpos)
        ax.set_xticklabels([str(n) for n in ns], fontsize=8.0)
        ax.set_ylim(0.54, 0.742)
        ax.set_title(title, loc="left", fontsize=9.3)
        if show_y:
            ax.set_ylabel("Dev Accuracy (n = 872)")
        if show_x:
            ax.set_xlabel("Training Pool Size N")

    outs = []
    # Compact 1x4 strip for main body
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.3), sharey=True)
    fig.subplots_adjust(wspace=0.10, top=0.78)
    for idx, (cfg_key, title) in enumerate(configs_4):
        draw_panel(axes[idx], cfg_key, title, show_y=(idx == 0), show_x=True)
    h, l = axes[0].get_legend_handles_labels()
    h.append(Line2D([0], [0], color=SLATE, ls="--", lw=1.3))
    l.append("N=2,048 Train only (G=1,000)")
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=5,
               frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.0)
    fig.suptitle(
        "Low-Data Sample Efficiency Across Rungs 1 to 4 (Dev Accuracy vs. Pool Size N)",
        fontsize=11.4, fontweight="bold", y=1.00, color=INK,
    )
    p1 = OUT / "ext_low_data_strip.png"
    fig.savefig(p1, pad_inches=0.12)
    plt.close(fig)
    outs.append(p1)

    # Full 2x3 version for Appendix B with balanced callout box
    fig2, axes2 = plt.subplots(2, 3, figsize=(13.6, 7.8))
    fig2.subplots_adjust(hspace=0.35, wspace=0.18)
    af = axes2.ravel()
    for idx, (cfg_key, title) in enumerate(configs_5):
        draw_panel(af[idx], cfg_key, title, show_y=(idx % 3 == 0), show_x=(idx >= 2))
    ax_leg = af[5]
    ax_leg.axis("off")
    h, l = af[0].get_legend_handles_labels()
    h.append(Line2D([0], [0], color=SLATE, ls="--", lw=1.3))
    l.append("Reference: N=2,048 Train only (G=1,000)")
    ax_leg.legend(h, l, loc="upper left", frameon=True, facecolor="#fafafa", edgecolor=AXIS,
                  fontsize=8.5, title="Conditions (Mean ± SD across seeds)", title_fontsize=8.8,
                  bbox_to_anchor=(0.02, 0.98))
    summary_txt = (
        "Balanced Efficiency Summary (Gemini K=2):\n"
        "• Matched-N gain at N=128–256: +5 to +11 pp\n"
        "  over Train only even at fixed G=1,000.\n"
        "• N=256 (8× fewer labels): beats N=2,048 Train\n"
        "  on Dev (fixed G=1k) and Test* (early stop).\n"
        "• N=128 caveat: fixed G=1k overfits on Test*\n"
        "  (64.47% on R4); early stopping ties R4 Test*\n"
        "  (67.67% vs 67.63%) while beating R1–R3 Test*."
    )
    ax_leg.text(0.02, 0.44, summary_txt, transform=ax_leg.transAxes, fontsize=7.9, va="top", ha="left",
                color=INK, linespacing=1.38,
                bbox=dict(boxstyle="round,pad=0.40", fc="#f3f8fe", ec=BLUE, lw=0.9))
    fig2.suptitle(
        "Full Low-Data Sample Efficiency Curves Across Rungs 1 to 4 (Pool Sizes N in {128..2,048})",
        fontsize=11.8, fontweight="bold", y=0.97, color=INK,
    )
    p2 = OUT / "ext_low_data_curve.png"
    fig2.savefig(p2, pad_inches=0.14)
    plt.close(fig2)
    outs.append(p2)
    return outs


# 7. Optimizer Geometry (2 clean panels: Cross-Editor Accuracy + Weight-Reaction Cosine/Norm)
def make_optimizers_figure() -> Path:
    opt2 = load_json("ext_optimizers/summary.json")
    opt34 = load_json("ext_optimizers_r3_r4/summary.json")
    traj = load_json("ext_trajectories/summary.json")
    mlp_k10 = opt2["main_mlp"]["K=10"]
    r2_edit_test = next(r for r in traj["runs"] if r["name"] == "main")["aggregate"]["iso_rounds"]["10"]["llm_only"]["test_acc"]["mean"] * 100.0
    r2_num_test = mlp_k10["adamw"]["aggregate"]["test"]["num_only_acc"]["mean"] * 100.0

    # Collect (cohort_label, edit_only, train_only, {opt: (mean, sd)})
    cohorts = []
    cohorts.append((
        "R2 mlp\nClaude (K=10)", r2_edit_test, r2_num_test,
        {
            "sgd_mom": (mlp_k10["sgd_mom"]["aggregate"]["test"]["llm_then_num_acc"]["mean"] * 100, mlp_k10["sgd_mom"]["aggregate"]["test"]["llm_then_num_acc"]["sd"] * 100),
            "adamw": (mlp_k10["adamw"]["aggregate"]["test"]["llm_then_num_acc"]["mean"] * 100, mlp_k10["adamw"]["aggregate"]["test"]["llm_then_num_acc"]["sd"] * 100),
            "l2sp": (mlp_k10["l2sp_plain"]["aggregate"]["test"]["llm_then_num_acc"]["mean"] * 100, mlp_k10["l2sp_plain"]["aggregate"]["test"]["llm_then_num_acc"]["sd"] * 100),
            "muon": (mlp_k10["muon_w1"]["aggregate"]["test"]["llm_then_num_acc"]["mean"] * 100, mlp_k10["muon_w1"]["aggregate"]["test"]["llm_then_num_acc"]["sd"] * 100),
            "mezo_5k": (mlp_k10["mezo_G5000_tklr"]["aggregate"]["test"]["llm_then_num_acc"]["mean"] * 100, mlp_k10["mezo_G5000_tklr"]["aggregate"]["test"]["llm_then_num_acc"]["sd"] * 100),
        },
    ))
    for key, lbl in [
        ("r3_gemini", "R3 deepmlp\nGemini (K=2)"),
        ("r3_astra", "R3 deepmlp\nAstra (K=2)"),
        ("r4_gemini", "R4 attn640\nGemini (K=2)"),
        ("r4_astra", "R4 attn640\nAstra (K=2)"),
    ]:
        c = opt34["cohorts"][key]["opts"]
        ed = c["adamw"]["edit_only_test"]["mean"] * 100
        nm = c["adamw"]["num_only_test"]["mean"] * 100
        cohorts.append((
            lbl, ed, nm,
            {
                "sgd_mom": (c["sgd_mom"]["l2n_test"]["mean"] * 100, c["sgd_mom"]["l2n_test"]["sd"] * 100),
                "adamw": (c["adamw"]["l2n_test"]["mean"] * 100, c["adamw"]["l2n_test"]["sd"] * 100),
                "l2sp": (c["l2sp"]["l2n_test"]["mean"] * 100, c["l2sp"]["l2n_test"]["sd"] * 100),
                "muon": (c["muon_all2d"]["l2n_test"]["mean"] * 100, c["muon_all2d"]["l2n_test"]["sd"] * 100),
                "mezo_5k": (c["mezo_5k"]["l2n_test"]["mean"] * 100, c["mezo_5k"]["l2n_test"]["sd"] * 100),
            },
        ))

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.2, 4.1), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.24})
    fig.subplots_adjust(top=0.78)

    opt_order = [
        ("sgd_mom", "SGD+Mom", RED),
        ("adamw", "AdamW", BLUE),
        ("l2sp", "L2-SP", AQUA),
        ("muon", "Muon", PURPLE),
        ("mezo_5k", "MeZO (5k)", ORANGE),
    ]
    x = np.arange(len(cohorts))
    w = 0.155
    offsets = np.array([-2, -1, 0, 1, 2]) * w

    for i, (ok, oname, col) in enumerate(opt_order):
        ms = [c[3][ok][0] for c in cohorts]
        sds = [c[3][ok][1] for c in cohorts]
        ax_a.bar(x + offsets[i], ms, width=w, yerr=sds, color=col, alpha=0.90,
                 capsize=1.8, error_kw={"lw": 0.8, "ecolor": INK2}, label=oname, zorder=3)

    # Reference ticks for Edit only and Train only (AdamW) per cohort
    for xi, (_, ed, nm, _) in enumerate(cohorts):
        ax_a.plot([xi - 0.41, xi + 0.41], [ed, ed], color=YELLOW, ls="--", lw=1.7, zorder=4,
                  label="Edit only" if xi == 0 else None)
        ax_a.plot([xi - 0.41, xi + 0.41], [nm, nm], color=SLATE, ls=":", lw=1.5, zorder=4,
                  label="Train only (AdamW)" if xi == 0 else None)

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([c[0] for c in cohorts], fontsize=7.8)
    ax_a.set_ylim(58.0, 73.5)
    ax_a.set_ylabel("Test / Test* Accuracy (%)")
    ax_a.set_title("(a) Edit First Across Optimizers, Editors & Rungs", loc="left", fontsize=9.8)

    # Panel (b): H3 Test* Retention vs. Gain over Edit only across R3 & R4 (Gemini & Astra)
    cohort_markers = [
        ("r3_gemini", "o", "R3 Gemini"),
        ("r3_astra", "s", "R3 Astra"),
        ("r4_gemini", "^", "R4 Gemini"),
        ("r4_astra", "D", "R4 Astra"),
    ]
    for ckey, mk, clbl in cohort_markers:
        c = opt34["cohorts"][ckey]["opts"]
        for ok, _, col in opt_order:
            omap = "muon_all2d" if ok == "muon" else ok
            ret_v = c[omap]["h3_ret_test"]["mean"] * 100.0
            gain_v = c[omap]["gap_l2n_edit_test"]["mean"] * 100.0
            ax_b.scatter(ret_v, gain_v, marker=mk, s=56, color=col, edgecolors="white", linewidths=0.7, zorder=4)

    ax_b.axhline(0.0, color=YELLOW, ls="--", lw=1.4, zorder=2)
    ax_b.annotate("R3 SGD+Mom\n(0.13–0.19x W1)", xy=(75.2, -1.90), xytext=(77.5, -2.95),
                  fontsize=7.2, fontweight="bold", color=RED,
                  arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
    ax_b.annotate("R3 Astra AdamW\n(W2 cos=0.684)", xy=(81.6, -1.04), xytext=(74.2, -0.78),
                  fontsize=7.1, fontweight="bold", color=BLUE,
                  arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
    ax_b.annotate("R3 Astra Muon\n(+0.75 pp)", xy=(86.4, 0.75), xytext=(77.2, 1.40),
                  fontsize=7.1, fontweight="bold", color=PURPLE,
                  arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.8))
    ax_b.annotate("R4 Astra Muon\n(92.4% ret, +1.19 pp)", xy=(92.4, 1.19), xytext=(89.0, 2.55),
                  fontsize=7.2, fontweight="bold", color=PURPLE,
                  arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.8))
    ax_b.annotate("R4 Gemini MeZO", xy=(84.1, -3.33), xytext=(77.2, -3.55),
                  fontsize=7.0, color=ORANGE,
                  arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8))

    m_handles = [Line2D([0], [0], marker=mk, color="none", markerfacecolor=INK2, markeredgecolor="white",
                        ms=7.0, label=clbl) for _, mk, clbl in cohort_markers]
    ax_b.legend(handles=m_handles, frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.5, loc="lower right")
    ax_b.set_xlim(73.5, 96.8)
    ax_b.set_ylim(-3.95, 3.25)
    ax_b.set_xlabel("H3 Test* Retention (%)")
    ax_b.set_ylabel("Training Gain Over Edit Only (pp)")
    ax_b.set_title("(b) Retention vs. Training Gain Over Edit Only (R3/R4)", loc="left", fontsize=9.8)

    h, l = ax_a.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=7,
               frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6)
    fig.suptitle(
        "Cross-Editor Optimizer Reactions Across R2 (Claude), R3 (Gemini & Astra), and R4 (Gemini & Astra)",
        fontsize=11.0, fontweight="bold", y=0.98, color=INK,
    )
    out = OUT / "ext_optimizers.png"
    fig.savefig(out, pad_inches=0.12)
    plt.close(fig)
    return out


# 8. Appendix A: R2 Claude early-learning curve (paper_frozen.png)
def make_r2_frozen_curve() -> Path:
    group = pd.read_csv(RESULTS / "report_inference/hypotheses_curves.csv").groupby("step").advantage_pp
    x, y, sd = group.mean().index.to_numpy(), group.mean().to_numpy(), group.std().to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 2.2))
    ax.set_xlim(-10, 1010)
    ax.set_xticks([0, 200, 400, 600, 800, 1000])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("AdamW updates")
    ax.set_ylim(-2.6, 20.5)
    ax.set_yticks([0, 5, 10, 15])
    ax.set_ylabel("Dev accuracy gain (pp)")
    ax.axhline(0, lw=0.8, color=AXIS)
    ax.fill_between(x, y - sd, y + sd, color="#dfe1e6", lw=0)
    ax.plot(x, y, marker="s", ms=4.2, mec="white", mew=0.55, lw=1.6, color=SLATE)
    for step, xy, align in [(0, (55, 18.2), "left"), (100, (250, 15.0), "left"), (1000, (940, 5.8), "right")]:
        val = group.mean().loc[step]
        lbl = "Before training" if step == 0 else f"Step {step:,}"
        ax.annotate(f"{lbl}: +{val:.2f} pp", (step, val), xytext=xy, ha=align, va="center", fontsize=8.0,
                    arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.7, shrinkA=2, shrinkB=4))
    out = OUT / "paper_frozen.png"
    fig.savefig(out, pad_inches=0.06)
    plt.close(fig)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    outs = [
        make_protocol_diagram(),
        make_scaling_ladder(),
        make_astra_r4_recall(),
        make_r4_tensor_asymmetry(),
        make_random_baselines(),
        *make_low_data_figures(),
        make_optimizers_figure(),
        make_r2_frozen_curve(),
    ]
    from PIL import Image
    for p in outs:
        with Image.open(p) as im:
            print(f"{p.relative_to(ROOT)}: {im.size[0]}x{im.size[1]} px, {p.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
