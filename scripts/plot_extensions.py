"""Generate 5 publication-grade extension figures and 2 structure diagrams (300 DPI) in figures/.

Reads exclusively from saved JSON/markdown summaries (zero paid API calls):
  - results/ext_trajectories/summary.json
  - results/ext_random_baselines/summary.json
  - results/ext_low_data/summary.json
  - results/ext_scale_attn640_gemini-4-neon/circuit_probe.json
  - results/ext_optimizers/summary.json
  - results/final_micro_checks.json
  - results/overnight_digest.md (verified reference)

Outputs:
  1. figures/ext_scaling_ladder.png
  2. figures/ext_random_baselines.png
  3. figures/ext_low_data_curve.png
  4. figures/ext_attn_circuit_probe.png
  5. figures/ext_optimizers.png
  6. figures/fig_pipeline_orders.png
  7. figures/fig_scaling_and_probes.png
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from plot_diagrams import generate_all_diagrams

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGDIR = ROOT / "figures"

# Consistent high-contrast palette (matches scripts/report.py + colorblind-safe accents)
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
YELLOW = "#f2a600"
PURPLE = "#7c5cbf"
RED = "#d63031"
SLATE = "#636e72"
INK = "#191919"
INK2 = "#555555"
GRID = "#e7e7e7"
AXIS = "#b8b8b8"

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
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


def load_json(rel_path: str) -> dict:
    with open(RESULTS / rel_path, "r", encoding="utf-8") as f:
        return json.load(f)


def mean_sd(vals: list[float] | np.ndarray) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return float(np.mean(arr)), sd


# ---------------------------------------------------------------------------
# Figure 1: Scaling Ladder (Rungs 1-4)
# ---------------------------------------------------------------------------
def plot_scaling_ladder(traj: dict, low_data: dict) -> Path:
    runs_by_name = {r["name"]: r for r in traj["runs"]}
    specs = [
        ("ext_scale_logreg_gemini-4-neon", "logreg_neon_k2",
         "Rung 1\nlogreg\n514p | Neon", False),
        ("main", "mlp_claude_main_k2",
         "Rung 2a\nmlp\n4.1k | Claude", True),
        ("pilot_gemini-4-neon", "mlp_neon_pilot_k2",
         "Rung 2b\nmlp\n4.1k | Neon", False),
        ("ext_scale_deepmlp_gemini-4-neon", "deepmlp_neon_k2",
         "Rung 3\ndeepmlp\n4.4k | Neon", False),
        ("ext_scale_attn640_gemini-4-neon", "attn640_neon_k2",
         "Rung 4\nattn640\n5.5k | Neon", False),
    ]

    labels_dev = [s[2] for s in specs]
    labels_test = [
        s[2].replace("\n", "\n[main test]\n", 1).replace("Rung 2a\n[main test]\n", "Rung 2a\n")
        if False else (
            s[2].rsplit("\n", 1)[0] + "\n[main test]\n" + s[2].rsplit("\n", 1)[1]
            if s[3] else s[2].rsplit("\n", 1)[0] + "\n[test*]\n" + s[2].rsplit("\n", 1)[1]
        )
        for s in specs
    ]

    conds = ["num_only", "llm_only", "llm_then_num", "num_then_llm"]
    cond_names = {
        "num_only": "Num only $N_G(\\theta_0)$",
        "llm_only": "LLM only $T_2(\\theta_0)$",
        "llm_then_num": "LLM $\\rightarrow$ Num $N_G(T_2(\\theta_0))$",
        "num_then_llm": "Num $\\rightarrow$ LLM $T_2(N_G(\\theta_0))$",
    }
    cond_colors = {
        "num_only": SLATE,
        "llm_only": YELLOW,
        "llm_then_num": BLUE,
        "num_then_llm": ORANGE,
    }

    dev_means = {c: [] for c in conds}
    dev_sds = {c: [] for c in conds}
    test_means = {c: [] for c in conds}
    test_sds = {c: [] for c in conds}
    s100_num_m, s100_num_s = [], []
    s100_l2n_m, s100_l2n_s = [], []
    cost_m, cost_s, k2_tot_m = [], [], []

    for run_name, ld_key, _, _ in specs:
        r = runs_by_name[run_name]
        ps = list(r["per_seed"].values())

        # Num only from per_seed curves (step 1000)
        nd = [s["adamw_num_only_curve"][-1]["eval"]["dev"]["acc"] for s in ps]
        nt = [s["adamw_num_only_curve"][-1]["eval"]["test"]["acc"] for s in ps]
        m, sd = mean_sd(nd)
        dev_means["num_only"].append(m)
        dev_sds["num_only"].append(sd)
        m, sd = mean_sd(nt)
        test_means["num_only"].append(m)
        test_sds["num_only"].append(sd)

        k2_agg = r["aggregate"]["iso_rounds"]["2"]
        for c in ["llm_only", "llm_then_num", "num_then_llm"]:
            dev_means[c].append(k2_agg[c]["dev_acc"]["mean"])
            dev_sds[c].append(k2_agg[c]["dev_acc"]["sd"])
            test_means[c].append(k2_agg[c]["test_acc"]["mean"])
            test_sds[c].append(k2_agg[c]["test_acc"]["sd"])

        # Step-100 at strictly matched K=2 from ext_low_data N=2048 curves
        ld_ps = low_data["configs"][ld_key]["per_N"]["2048"]["per_seed"]
        v_num100 = [next(x["dev"]["acc"] for x in v["num_only"]["curve"] if x["step"] == 100)
                    for v in ld_ps.values()]
        v_l2n100 = [next(x["dev"]["acc"] for x in v["llm_then_num"]["curve"] if x["step"] == 100)
                    for v in ld_ps.values()]
        m, sd = mean_sd(v_num100)
        s100_num_m.append(m)
        s100_num_s.append(sd)
        m, sd = mean_sd(v_l2n100)
        s100_l2n_m.append(m)
        s100_l2n_s.append(sd)

        # Cost per round across K=2 init rounds
        rd_costs = [rd["budget"]["round_cost_usd"] for s in ps for rd in s["rounds_init"][:2]]
        m, sd = mean_sd(rd_costs)
        cost_m.append(m)
        cost_s.append(sd)
        tot_k2 = [sum(rd["budget"]["round_cost_usd"] for rd in s["rounds_init"][:2]) for s in ps]
        k2_tot_m.append(float(np.mean(tot_k2)))

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8))
    fig.subplots_adjust(hspace=0.44, wspace=0.22)
    x = np.arange(len(specs))
    w = 0.19
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * w

    # (a) Matched K=2 Dev Accuracy
    ax = axes[0, 0]
    for i, c in enumerate(conds):
        bars = ax.bar(
            x + offsets[i], dev_means[c], width=w, yerr=dev_sds[c],
            color=cond_colors[c], alpha=0.90, capsize=2.5,
            error_kw={"lw": 1.0, "ecolor": INK2}, label=cond_names[c], zorder=3,
        )
        if c == "llm_then_num":
            for b, m, sd in zip(bars, dev_means[c], dev_sds[c]):
                ax.text(b.get_x() + b.get_width() / 2, m + sd + 0.004,
                        f"{m:.3f}", ha="center", va="bottom", fontsize=7.5,
                        fontweight="bold", color=BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_dev, fontsize=8.2)
    ax.set_ylim(0.50, 0.775)
    ax.set_ylabel("Dev Accuracy (n = 872)")
    ax.set_title("(a) Primary Dev Accuracy at Matched K = 2", loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.8, loc="upper left", ncol=2)

    # (b) Matched K=2 Test / Exploratory test* Accuracy
    ax = axes[0, 1]
    for i, c in enumerate(conds):
        bars = ax.bar(
            x + offsets[i], test_means[c], width=w, yerr=test_sds[c],
            color=cond_colors[c], alpha=0.90, capsize=2.5,
            error_kw={"lw": 1.0, "ecolor": INK2}, zorder=3,
        )
        if c == "llm_then_num":
            for b, m, sd in zip(bars, test_means[c], test_sds[c]):
                ax.text(b.get_x() + b.get_width() / 2, m + sd + 0.004,
                        f"{m:.3f}", ha="center", va="bottom", fontsize=7.5,
                        fontweight="bold", color=BLUE)
    # Subtle separator shading for exploratory test* vs frozen main test
    ax.axvspan(0.5, 1.5, color="#f4f8fd", zorder=0)
    ax.text(1.0, 0.768, "frozen main", ha="center", va="top", fontsize=7.5, color=INK2, style="italic")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_test, fontsize=8.0)
    ax.set_ylim(0.50, 0.775)
    ax.set_ylabel("Test / Exploratory test* Accuracy (n = 1,821)")
    ax.set_title("(b) Frozen Test (Rung 2a) & Exploratory test* (Others) at K = 2", loc="left")

    # (c) Step-100 Early-Learning Acceleration
    ax = axes[1, 0]
    w2 = 0.32
    ax.bar(x - w2 / 2, s100_num_m, width=w2, yerr=s100_num_s, color=SLATE, alpha=0.88,
           capsize=3, error_kw={"lw": 1.0, "ecolor": INK2}, label="Num only @ step 100", zorder=3)
    bars_l2n = ax.bar(x + w2 / 2, s100_l2n_m, width=w2, yerr=s100_l2n_s, color=AQUA, alpha=0.90,
                      capsize=3, error_kw={"lw": 1.0, "ecolor": INK2}, label="LLM $\\rightarrow$ Num @ step 100 (K=2)", zorder=3)
    for idx, (b, m_n, m_l, sd_l) in enumerate(zip(bars_l2n, s100_num_m, s100_l2n_m, s100_l2n_s)):
        gain_pp = (m_l - m_n) * 100
        ax.text(b.get_x() + b.get_width() / 2, m_l + sd_l + 0.006,
                f"{m_l:.3f}\n(+{gain_pp:.1f} pp)", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color="#007f66")
    ax.axhline(0.50, color=AXIS, ls=":", lw=1.0, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_dev, fontsize=8.3)
    ax.set_ylim(0.45, 0.765)
    ax.set_ylabel("Step-100 Dev Accuracy")
    ax.set_title("(c) Early-Learning Acceleration at Step 100 (Matched K = 2)", loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.2, loc="upper left")

    # (d) Editor Cost per Round (K=2 init)
    ax = axes[1, 1]
    bar_colors = [BLUE if not is_claude else PURPLE for _, _, _, is_claude in specs]
    bars_c = ax.bar(x, cost_m, width=0.50, yerr=cost_s, color=bar_colors, alpha=0.88,
                    capsize=3.5, error_kw={"lw": 1.0, "ecolor": INK2}, zorder=3)
    for b, m, sd, tot in zip(bars_c, cost_m, cost_s, k2_tot_m):
        ax.text(b.get_x() + b.get_width() / 2, m + sd + 0.015,
                f"${m:.2f}/rd\n(${tot:.2f} K=2)", ha="center", va="bottom",
                fontsize=7.7, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_dev, fontsize=8.3)
    ax.set_ylim(0.0, 0.62)
    ax.set_ylabel("Editor Cost / Round (USD)")
    ax.set_title("(d) Editor Cost per Round (K = 2 Init Rounds, Mean $\\pm$ SD)", loc="left")
    legend_handles = [
        Patch(facecolor=BLUE, alpha=0.88, label="Gemini 4 Neon (medium thinking)"),
        Patch(facecolor=PURPLE, alpha=0.88, label="Claude (high effort, main)"),
    ]
    ax.legend(handles=legend_handles, frameon=True, facecolor="white", edgecolor=GRID,
              fontsize=8.0, loc="upper left")

    fig.suptitle(
        "Complexity Scaling Ladder Across Rungs 1 to 4 (514 to 5,538 Parameters, Matched K = 2)",
        fontsize=12.5, fontweight="bold", y=0.98, color=INK,
    )
    out = FIGDIR / "ext_scaling_ladder.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: 50-Seed Random Baselines
# ---------------------------------------------------------------------------
def plot_random_baselines(rb: dict) -> Path:
    panels = [
        {
            "arch": "logreg",
            "title": "(a) Rung 1: logreg (514p, Neon K = 2)",
            "primary_rung": "logreg_neon_k2",
            "primary_label": "LLM$\\rightarrow$Num (Neon K=2)",
            "secondary_rung": None,
        },
        {
            "arch": "mlp",
            "title": "(b) Rung 2: mlp (4,146p, Claude & Neon K = 2)",
            "primary_rung": "mlp_claude_k2",
            "primary_label": "LLM$\\rightarrow$Num (Claude K=2)",
            "secondary_rung": "mlp_neon_k2",
            "secondary_label": "LLM$\\rightarrow$Num (Neon K=2)",
        },
        {
            "arch": "deepmlp",
            "title": "(c) Rung 3: deepmlp (4,418p, Neon K = 2)",
            "primary_rung": "deepmlp_neon_k2",
            "primary_label": "LLM$\\rightarrow$Num (Neon K=2)",
            "secondary_rung": None,
        },
        {
            "arch": "attn640",
            "title": "(d) Rung 4: attn640 (5,538p, Neon K = 2; K = 3 ref)",
            "primary_rung": "attn640_neon_k2",
            "primary_label": "LLM$\\rightarrow$Num (Neon K=2)",
            "secondary_rung": "attn640_neon_k3",
            "secondary_label": "LLM$\\rightarrow$Num (Neon K=3)",
        },
    ]

    fig = plt.figure(figsize=(13.6, 8.6))
    outer = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.18)

    for idx, p in enumerate(panels):
        arch = p["arch"]
        vals = np.array([v["dev_acc"] for v in rb["random_50_seeds"][arch]["per_seed"].values()])
        dist_mean = rb["random_50_seeds"][arch]["summary"]["dev_acc"]["mean"]
        dist_sd = rb["random_50_seeds"][arch]["summary"]["dev_acc"]["sd"]
        best50 = rb["best_of_m"][arch]["50"]["criteria"]["feedback_ce"]["dev_acc"]["mean"]

        r1 = rb["rungs"][p["primary_rung"]]
        l2n1 = r1["vs_50_seed_dist"]["dev"]["llm_then_num_mean"]
        pct1 = r1["vs_50_seed_dist"]["dev"]["empirical_pct_le"]
        z1 = r1["vs_50_seed_dist"]["dev"]["z_score"]
        perm1 = r1["aggregate"]["perm_tk_then_num"]["dev_acc"]["mean"]

        # Broken x-axis per panel: left shows far-left Permuted-T_K control [0.54, 0.635],
        # right shows the full 50-seed histogram + Best-of-50 + LLM->Num [0.638, 0.725].
        sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[idx], width_ratios=[1.0, 3.6], wspace=0.06)
        ax_l = fig.add_subplot(sub[0, 0])
        ax_r = fig.add_subplot(sub[0, 1], sharey=ax_l)

        bins = np.linspace(0.638, 0.724, 24)
        ax_r.hist(vals, bins=bins, color=SLATE, alpha=0.45, edgecolor="white", linewidth=0.8, zorder=2,
                  label="50-seed Num only")
        ax_r.axvline(dist_mean, color=SLATE, ls=":", lw=1.4, zorder=3)
        ax_r.axvline(best50, color=YELLOW, ls="--", lw=2.0, zorder=4, label="Best-of-50 (fb CE)")
        ax_r.axvline(l2n1, color=BLUE, ls="-", lw=2.4, zorder=5, label=p["primary_label"])

        # Plot Permuted-T_K on whichever axis contains it
        def plot_perm(val: float, color: str, ls: str, lbl: str):
            target = ax_l if val < 0.636 else ax_r
            target.axvline(val, color=color, ls=ls, lw=2.1, zorder=4, label=lbl)

        plot_perm(perm1, RED, "-.", f"Permuted-$T_K\\rightarrow$Num ({perm1:.3f})")

        if p["secondary_rung"]:
            r2 = rb["rungs"][p["secondary_rung"]]
            l2n2 = r2["vs_50_seed_dist"]["dev"]["llm_then_num_mean"]
            pct2 = r2["vs_50_seed_dist"]["dev"]["empirical_pct_le"]
            z2 = r2["vs_50_seed_dist"]["dev"]["z_score"]
            perm2 = r2["aggregate"]["perm_tk_then_num"]["dev_acc"]["mean"]
            ax_r.axvline(l2n2, color=AQUA, ls="-", lw=2.4, zorder=5, label=p["secondary_label"])
            if p["secondary_rung"] == "mlp_neon_k2":
                plot_perm(perm2, PURPLE, "-.", f"Perm-$T_2$ Neon ({perm2:.3f})")

        ax_l.set_xlim(0.540, 0.636)
        ax_r.set_xlim(0.638, 0.726)

        # Clean broken-axis styling
        ax_l.spines["right"].set_visible(False)
        ax_r.spines["left"].set_visible(False)
        ax_r.tick_params(labelleft=False, left=False)
        d = 0.018
        kwargs = dict(transform=ax_l.transAxes, color=AXIS, clip_on=False, lw=1.1)
        ax_l.plot((1 - d * 2.5, 1 + d * 2.5), (-d, +d), **kwargs)
        kwargs.update(transform=ax_r.transAxes)
        ax_r.plot((-d * 0.7, +d * 0.7), (-d, +d), **kwargs)

        ymax = ax_r.get_ylim()[1]
        ylim_top = max(ymax * 1.42, 14.5)
        ax_l.set_ylim(0, ylim_top)
        ax_r.set_ylim(0, ylim_top)

        # Annotations placed cleanly without collision
        # Permuted text
        if perm1 < 0.636:
            if perm1 > 0.608:
                ax_l.text(perm1 - 0.003, ylim_top * 0.68, f"Perm-$T_K$\n{perm1:.3f}",
                          color=RED, fontsize=7.8, fontweight="bold", ha="right", va="center")
            else:
                ax_l.text(perm1 + 0.003, ylim_top * 0.68, f"Perm-$T_K$\n{perm1:.3f}",
                          color=RED, fontsize=7.8, fontweight="bold", ha="left", va="center")
        else:
            ax_r.text(perm1 - 0.0015, ylim_top * 0.74, f"Perm (Claude)\n{perm1:.3f}",
                      color=RED, fontsize=7.5, fontweight="bold", ha="right", va="top")

        if p["secondary_rung"] == "mlp_neon_k2":
            ax_l.text(perm2 + 0.003, ylim_top * 0.45, f"Perm (Neon)\n{perm2:.3f}",
                      color=PURPLE, fontsize=7.5, fontweight="bold", ha="left", va="center")

        # Best-of-50 text (clean pill so it never collides with histogram bars/lines)
        best_ha = "right" if idx != 2 else "right"
        best_x = best50 - 0.0018
        best_y = ylim_top * 0.80 if idx != 1 else ylim_top * 0.77
        if idx == 3:
            best_x = best50 - 0.0022
            best_y = ylim_top * 0.80
        ax_r.text(best_x, best_y, f"Best-50\n{best50:.3f}",
                  color="#9e6700", fontsize=7.5, fontweight="bold", ha=best_ha, va="top",
                  bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=YELLOW, alpha=0.92, lw=0.6), zorder=6)

        # Primary LLM->Num annotation
        if p["secondary_rung"] is None:
            ax_r.text(l2n1 - 0.0018 if l2n1 > 0.704 else l2n1 + 0.0018,
                      ylim_top * 0.65,
                      f"LLM$\\rightarrow$Num\n{l2n1:.3f}\n({pct1:.0f}th pct, z=+{z1:.2f})",
                      color=BLUE, fontsize=7.8, fontweight="bold",
                      ha="right" if l2n1 > 0.704 else "left", va="top",
                      bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=BLUE, alpha=0.92, lw=0.7), zorder=6)
        elif p["secondary_rung"] == "mlp_neon_k2":
            ax_r.text(l2n1 + 0.0018, ylim_top * 0.54,
                      f"Claude K=2: {l2n1:.3f}\n({pct1:.0f}th, z=+{z1:.2f})",
                      color=BLUE, fontsize=7.3, fontweight="bold", ha="left", va="top",
                      bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=BLUE, alpha=0.92, lw=0.7), zorder=6)
            ax_r.text(l2n2 + 0.0018, ylim_top * 0.83,
                      f"Neon K=2: {l2n2:.3f}\n({pct2:.0f}th, z=+{z2:.2f})",
                      color="#007f66", fontsize=7.3, fontweight="bold", ha="left", va="top",
                      bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=AQUA, alpha=0.92, lw=0.7), zorder=6)
        else:  # attn640 K=2 & K=3
            ax_r.text(l2n1 - 0.0015, ylim_top * 0.58,
                      f"K=2: {l2n1:.3f}\n({pct1:.0f}th, z=+{z1:.2f})",
                      color=BLUE, fontsize=7.4, fontweight="bold", ha="right", va="top",
                      bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=BLUE, alpha=0.92, lw=0.7), zorder=6)
            ax_r.text(l2n2 - 0.0015, ylim_top * 0.84,
                      f"K=3: {l2n2:.3f}\n({pct2:.0f}th, z=+{z2:.2f})",
                      color="#007f66", fontsize=7.4, fontweight="bold", ha="right", va="top",
                      bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=AQUA, alpha=0.92, lw=0.7), zorder=6)

        # 50-seed mean±SD badge in upper-left of right subpanel (above Best-50)
        ax_r.text(0.02, 0.98, f"50-seed mean: {dist_mean:.3f} $\\pm$ {dist_sd:.3f}",
                  transform=ax_r.transAxes, fontsize=7.6, color=INK2, va="top", ha="left",
                  bbox=dict(boxstyle="round,pad=0.18", fc="#f7f7f7", ec=GRID, lw=0.7, alpha=0.96), zorder=7)

        ax_l.set_xticks([0.56, 0.60])
        ax_r.set_xticks([0.64, 0.66, 0.68, 0.70, 0.72])
        if idx % 2 == 0:
            ax_l.set_ylabel("Seed Count (out of 50)")
        if idx >= 2:
            ax_r.set_xlabel("Dev Accuracy (n = 872)")

        # Span title across both sub-axes using the outer subplot spec
        ax_title = fig.add_subplot(outer[idx], frameon=False)
        ax_title.tick_params(labelcolor="none", top=False, bottom=False, left=False, right=False)
        ax_title.grid(False)
        ax_title.set_title(p["title"], loc="left", pad=8)

    # Shared figure-level legend at bottom
    legend_handles = [
        Patch(facecolor=SLATE, alpha=0.45, edgecolor="white", label="50-seed Num only $N_G(\\theta_0)$"),
        Line2D([0], [0], color=YELLOW, ls="--", lw=2.0, label="Best-of-50 (feedback CE)"),
        Line2D([0], [0], color=BLUE, ls="-", lw=2.4, label="LLM$\\rightarrow$Num mean (primary K=2)"),
        Line2D([0], [0], color=AQUA, ls="-", lw=2.4, label="LLM$\\rightarrow$Num mean (Neon K=2 in b; K=3 in d)"),
        Line2D([0], [0], color=RED, ls="-.", lw=2.1, label="Permuted-$T_K\\rightarrow$Num mean"),
        Line2D([0], [0], color=PURPLE, ls="-.", lw=2.1, label="Permuted-$T_2\\rightarrow$Num (Neon in b)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True,
               facecolor="white", edgecolor=GRID, fontsize=8.4, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(
        "LLM-Initialized Models Beat 50 Random Initializations, Best-of-50 Selection, and Permuted-Weight Controls",
        fontsize=12.0, fontweight="bold", y=0.98, color=INK,
    )
    out = FIGDIR / "ext_random_baselines.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Low-Data Sample-Efficiency Curves
# ---------------------------------------------------------------------------
def plot_low_data_curve(low_data: dict) -> Path:
    configs = [
        ("logreg_neon_k2", "(a) Rung 1: logreg (Neon K = 2)"),
        ("mlp_claude_main_k2", "(b) Rung 2a: mlp (Claude K = 2)"),
        ("mlp_neon_pilot_k2", "(c) Rung 2b: mlp (Neon K = 2)"),
        ("deepmlp_neon_k2", "(d) Rung 3: deepmlp (Neon K = 2)"),
        ("attn640_neon_k2", "(e) Rung 4: attn640 (Neon K = 2)"),
    ]
    ns = [128, 256, 512, 1024, 2048]
    xpos = np.arange(len(ns))

    fig, axes = plt.subplots(2, 3, figsize=(13.6, 8.2), sharey=True)
    fig.subplots_adjust(hspace=0.34, wspace=0.14)
    axes_flat = axes.ravel()

    efficiency_notes = []
    for idx, (cfg_key, title) in enumerate(configs):
        ax = axes_flat[idx]
        per_n = low_data["configs"][cfg_key]["per_N"]

        num_fix_m = [per_n[str(n)]["aggregate"]["fixed_1000"]["dev"]["num_only_acc"]["mean"] for n in ns]
        num_fix_s = [per_n[str(n)]["aggregate"]["fixed_1000"]["dev"]["num_only_acc"]["sd"] for n in ns]
        l2n_fix_m = [per_n[str(n)]["aggregate"]["fixed_1000"]["dev"]["llm_then_num_acc"]["mean"] for n in ns]
        l2n_fix_s = [per_n[str(n)]["aggregate"]["fixed_1000"]["dev"]["llm_then_num_acc"]["sd"] for n in ns]

        num_bce_m = [per_n[str(n)]["aggregate"]["best_dev_ce"]["dev"]["num_only_acc"]["mean"] for n in ns]
        l2n_bce_m = [per_n[str(n)]["aggregate"]["best_dev_ce"]["dev"]["llm_then_num_acc"]["mean"] for n in ns]
        l2n_bce_s = [per_n[str(n)]["aggregate"]["best_dev_ce"]["dev"]["llm_then_num_acc"]["sd"] for n in ns]

        ref_n2048 = num_fix_m[-1]

        ax.axhline(ref_n2048, color=SLATE, ls="--", lw=1.4, alpha=0.85, zorder=1)
        ax.text(0.97, 0.05, f"-- N=2,048 Num only: {ref_n2048:.3f}",
                transform=ax.transAxes, fontsize=7.6, color=SLATE, fontweight="bold",
                va="bottom", ha="right",
                bbox=dict(boxstyle="round,pad=0.20", fc="#f7f7f7", ec=GRID, lw=0.7, alpha=0.95))

        ax.errorbar(xpos, num_fix_m, yerr=num_fix_s, color=SLATE, marker="o", ms=5, lw=1.8,
                    capsize=2.5, label="Num only (G=1,000)", zorder=3)
        ax.plot(xpos, num_bce_m, color=SLATE, marker="^", ms=4.5, lw=1.3, ls=":",
                label="Num only (best dev CE)", zorder=3)
        ax.errorbar(xpos, l2n_fix_m, yerr=l2n_fix_s, color=ORANGE, marker="s", ms=5, lw=1.9,
                    capsize=2.5, label="LLM$\\rightarrow$Num (G=1,000)", zorder=4)
        ax.errorbar(xpos, l2n_bce_m, yerr=l2n_bce_s, color=BLUE, marker="D", ms=5.2, lw=2.2,
                    capsize=2.5, label="LLM$\\rightarrow$Num (best dev CE)", zorder=5)

        # Find earliest N where best-dev-CE LLM->Num meets/exceeds N=2,048 Num only
        beat_n = next((n for n, m in zip(ns, l2n_bce_m) if m >= ref_n2048), None)
        short = title.split(": ")[1]
        if beat_n is not None:
            factor = 2048 // beat_n
            efficiency_notes.append(f"{short}: N={beat_n} ({factor}× fewer) beats N=2,048 Num")
        else:
            efficiency_notes.append(f"{short}: matches at N=1,024–2,048")

        ax.set_xticks(xpos)
        ax.set_xticklabels([str(n) for n in ns], fontsize=8.5)
        ax.set_ylim(0.54, 0.745)
        ax.set_title(title, loc="left", fontsize=9.8)
        if idx % 3 == 0:
            ax.set_ylabel("Dev Accuracy (n = 872)")
        if idx >= 2:
            ax.set_xlabel("Training Pool Size N")

    # Panel 6: dedicated legend + sample-efficiency summary box
    ax_leg = axes_flat[5]
    ax_leg.axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color=SLATE, ls="--", lw=1.4))
    labels.append("Reference: N=2,048 Num only (G=1,000)")
    ax_leg.legend(handles, labels, loc="upper left", frameon=True, facecolor="#fafafa",
                  edgecolor=AXIS, fontsize=8.8, title="Conditions (Mean ± SD across seeds)",
                  title_fontsize=9.0, bbox_to_anchor=(0.02, 0.98))

    summary_txt = "Sample Efficiency (best-dev-CE LLM→Num\nvs. N=2,048 Num only):\n• " + "\n• ".join(efficiency_notes)
    ax_leg.text(0.03, 0.42, summary_txt, transform=ax_leg.transAxes,
                fontsize=8.2, va="top", ha="left", color=INK,
                linespacing=1.42,
                bbox=dict(boxstyle="round,pad=0.45", fc="#f3f8fe", ec=BLUE, lw=0.9))

    fig.suptitle(
        "Low-Data Sample Efficiency Across Rungs 1 to 4 (Pool Sizes N in {128, 256, 512, 1,024, 2,048})",
        fontsize=12.2, fontweight="bold", y=0.98, color=INK,
    )
    out = FIGDIR / "ext_low_data_curve.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: attn640 Mechanistic Circuit Probe
# ---------------------------------------------------------------------------
def plot_attn_circuit_probe(probe: dict, micro: dict) -> Path:
    ckpts = ["NG_theta0", "T2_theta0", "NG_T2_theta0", "T3_theta0", "NG_T3_theta0", "T2_NG_theta0"]
    ckpt_labels = [
        "$N_G(\\theta_0)$\n(Num)",
        "$T_2(\\theta_0)$\n(LLM)",
        "$N_G(T_2)$\n(L$\\rightarrow$N)",
        "$T_3(\\theta_0)$\n(LLM)",
        "$N_G(T_3)$\n(L$\\rightarrow$N)",
        "$T_2(N_G)$\n(N$\\rightarrow$L)",
    ]
    ckpt_colors = [SLATE, YELLOW, BLUE, "#e59400", AQUA, ORANGE]

    fig = plt.figure(figsize=(15.0, 5.5))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[0.95, 1.05, 1.32], wspace=0.27)

    # (a) neg->sent attention mass on dev_neg (n=200)
    ax_a = fig.add_subplot(gs[0, 0])
    mass_agg = probe["aggregate"]["dev_neg_attn_mass"]
    unif_base = mass_agg["NG_theta0"]["uniform_sent_baseline"]["mean"]
    m_vals = [mass_agg[c]["neg_to_sent_mass"]["mean"] for c in ckpts]
    m_sds = [mass_agg[c]["neg_to_sent_mass"]["sd"] for c in ckpts]
    xa = np.arange(len(ckpts))
    bars_a = ax_a.bar(xa, m_vals, width=0.58, yerr=m_sds, color=ckpt_colors, alpha=0.90,
                      capsize=2.5, error_kw={"lw": 1.0, "ecolor": INK2}, zorder=3)
    ax_a.axhline(unif_base, color=RED, ls="--", lw=1.6, zorder=4,
                 label=f"Uniform 1/L baseline ({unif_base:.3f})")
    for b, m, sd in zip(bars_a, m_vals, m_sds):
        ax_a.text(b.get_x() + b.get_width() / 2, m + sd + 0.008, f"{m:.3f}",
                  ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=INK)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(ckpt_labels, fontsize=7.8)
    ax_a.set_ylim(0, 0.56)
    ax_a.set_ylabel("Mean Attention Mass (neg $\\rightarrow$ sent)")
    ax_a.set_title("(a) Negation-to-Sentiment Attention Mass\n(dev_neg, n = 200)", loc="left")
    ax_a.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.8, loc="upper right")

    # (b) Confound-free Uniform 1/L ablation drop on dev_neg & test*_neg
    ax_b = fig.add_subplot(gs[0, 1])
    abl_dev = probe["aggregate"]["ablations"]
    abl_test = micro["block2_diagnostics"]["test_neg_ablations"]["aggregate"]
    d_dev_m = [abl_dev[c]["drops_from_normal"]["uniform"]["dev_neg"]["mean"] * 100 for c in ckpts]
    d_dev_s = [abl_dev[c]["drops_from_normal"]["uniform"]["dev_neg"]["sd"] * 100 for c in ckpts]
    d_tst_m = [abl_test[c]["drops_from_normal"]["uniform"]["mean"] * 100 for c in ckpts]
    d_tst_s = [abl_test[c]["drops_from_normal"]["uniform"]["sd"] * 100 for c in ckpts]

    w = 0.36
    bars_b1 = ax_b.bar(xa - w / 2, d_dev_m, width=w, yerr=d_dev_s, color=BLUE, alpha=0.90,
                       capsize=2.3, error_kw={"lw": 0.9, "ecolor": INK2}, label="dev_neg (n = 200)", zorder=3)
    bars_b2 = ax_b.bar(xa + w / 2, d_tst_m, width=w, yerr=d_tst_s, color=PURPLE, alpha=0.85,
                       capsize=2.3, error_kw={"lw": 0.9, "ecolor": INK2}, label="test*_neg (n = 371, expl.)", zorder=3)
    ax_b.axhline(0.0, color=INK2, lw=1.0, zorder=2)
    for b, m, sd in zip(bars_b1, d_dev_m, d_dev_s):
        y_pos = m + sd + 0.28 if m >= 0 else m - sd - 0.28
        va = "bottom" if m >= 0 else "top"
        ax_b.text(b.get_x() + b.get_width() / 2 - 0.03, y_pos, f"{m:+.1f}",
                  ha="center", va=va, fontsize=6.8, color=BLUE, fontweight="bold")
    for b, m, sd in zip(bars_b2, d_tst_m, d_tst_s):
        y_pos = m + sd + 0.28 if m >= 0 else m - sd - 0.28
        va = "bottom" if m >= 0 else "top"
        ax_b.text(b.get_x() + b.get_width() / 2 + 0.04, y_pos, f"{m:+.1f}",
                  ha="center", va=va, fontsize=6.8, color=PURPLE, fontweight="bold")
    ax_b.set_xticks(xa)
    ax_b.set_xticklabels(ckpt_labels, fontsize=7.8)
    ax_b.set_ylim(-3.2, 9.2)
    ax_b.set_ylabel("Accuracy Drop: Normal $-$ Uniform 1/L (pp)")
    ax_b.set_title("(b) Confound-Free Uniform 1/L Ablation\nDrop on Negation Slices", loc="left")
    ax_b.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.8, loc="upper left")

    # (c) Minimal-pair DirFlip & AlignedDelta across NG, T2/T3, NG(TK), and L2-SP
    sub_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], hspace=0.16)
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    ax_c2 = fig.add_subplot(sub_c[1, 0], sharex=ax_c1)

    mp_base = micro["block2_diagnostics"]["minimal_pair_base_margins"]["aggregate"]
    b1_k2 = micro["block1_attn640_l2sp"]["aggregate"]["K=2"]["l2sp_grid"]
    b1_k3 = micro["block1_attn640_l2sp"]["aggregate"]["K=3"]["l2sp_grid"]

    c_entries = [
        ("$N_G$", mp_base["NG_theta0"], SLATE),
        ("$T_2$", mp_base["T2_theta0"], YELLOW),
        ("$N_G(T_2)$", mp_base["NG_T2_theta0"], BLUE),
        ("L2-SP\nK2,$\\lambda$5", b1_k2["lam=5"]["minimal_pairs"]["overall"], "#195ca8"),
        ("$T_3$", mp_base["T3_theta0"], "#e59400"),
        ("$N_G(T_3)$", mp_base["NG_T3_theta0"], AQUA),
        ("L2-SP\nK3,$\\lambda$5", b1_k3["lam=5"]["minimal_pairs"]["overall"], "#007f66"),
        ("$T_2(N_G)$", mp_base["T2_NG_theta0"], ORANGE),
    ]
    xc = np.arange(len(c_entries))
    c_labels = [e[0] for e in c_entries]
    c_colors = [e[2] for e in c_entries]
    dirflip_m = [e[1]["dir_flip_rate"]["mean"] for e in c_entries]
    dirflip_s = [e[1]["dir_flip_rate"]["sd"] for e in c_entries]
    alignd_m = [e[1]["aligned_logit_shift"]["mean"] for e in c_entries]
    alignd_s = [e[1]["aligned_logit_shift"]["sd"] for e in c_entries]
    z_unneg = [e[1]["mean_abs_unneg_margin"]["mean"] for e in c_entries]

    bars_c1 = ax_c1.bar(xc, dirflip_m, width=0.58, yerr=dirflip_s, color=c_colors, alpha=0.90,
                        capsize=2.2, error_kw={"lw": 0.9, "ecolor": INK2}, zorder=3)
    for b, m, sd in zip(bars_c1, dirflip_m, dirflip_s):
        ax_c1.text(b.get_x() + b.get_width() / 2, m + sd + 0.015, f"{m:.2f}",
                   ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=INK)
    ax_c1.set_ylim(0, 0.78)
    ax_c1.set_ylabel("DirFlip Rate")
    ax_c1.tick_params(labelbottom=False)
    ax_c1.set_title("(c) 48 Minimal Pairs: DirFlip vs. Aligned$\\Delta$ (with $|z_{\\mathrm{base}}|$)", loc="left")

    bars_c2 = ax_c2.bar(xc, alignd_m, width=0.58, yerr=alignd_s, color=c_colors, alpha=0.82,
                        capsize=2.2, error_kw={"lw": 0.9, "ecolor": INK2}, zorder=3)
    for b, m, sd, zu in zip(bars_c2, alignd_m, alignd_s, z_unneg):
        ax_c2.text(b.get_x() + b.get_width() / 2, m + sd + 0.14, f"{m:+.2f}\n|z|={zu:.1f}",
                   ha="center", va="bottom", fontsize=6.2, color=INK)
    ax_c2.axhline(0.0, color=INK2, lw=0.9, zorder=2)
    ax_c2.set_ylim(0, 5.75)
    ax_c2.set_ylabel("Aligned$\\Delta$ (logits)")
    ax_c2.set_xticks(xc)
    ax_c2.set_xticklabels(c_labels, fontsize=7.3)

    fig.suptitle(
        "attn640 Mechanistic Probe: Editor Attention Circuits Survive AdamW While Margin Inflation Masks DirFlip",
        fontsize=11.8, fontweight="bold", y=1.02, color=INK,
    )
    out = FIGDIR / "ext_attn_circuit_probe.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 5: Optimizer Geometry Comparison & logreg L2-SP Overfitting Control
# ---------------------------------------------------------------------------
def plot_optimizers(opt: dict, traj: dict) -> Path:
    mlp_k10 = opt["main_mlp"]["K=10"]
    runs_by_name = {r["name"]: r for r in traj["runs"]}
    t10_dev = runs_by_name["main"]["aggregate"]["iso_rounds"]["10"]["llm_only"]["dev_acc"]["mean"]
    t10_test = runs_by_name["main"]["aggregate"]["iso_rounds"]["10"]["llm_only"]["test_acc"]["mean"]

    opt_specs = [
        ("adamw", "AdamW"),
        ("sgd_mom", "SGD+Mom"),
        ("l2sp_plain", "L2-SP\n(plain)"),
        ("muon_w1", "Muon\n(W1)"),
        ("mezo_G1000", "MeZO\n(G=1k)"),
        ("mezo_G5000_tklr", "MeZO\n(G=5k)"),
    ]
    x = np.arange(len(opt_specs))

    num_dev_m = [mlp_k10[k]["aggregate"]["dev"]["num_only_acc"]["mean"] for k, _ in opt_specs]
    num_dev_s = [mlp_k10[k]["aggregate"]["dev"]["num_only_acc"]["sd"] for k, _ in opt_specs]
    l2n_dev_m = [mlp_k10[k]["aggregate"]["dev"]["llm_then_num_acc"]["mean"] for k, _ in opt_specs]
    l2n_dev_s = [mlp_k10[k]["aggregate"]["dev"]["llm_then_num_acc"]["sd"] for k, _ in opt_specs]

    l2n_tst_m = [mlp_k10[k]["aggregate"]["test"]["llm_then_num_acc"]["mean"] for k, _ in opt_specs]
    l2n_tst_s = [mlp_k10[k]["aggregate"]["test"]["llm_then_num_acc"]["sd"] for k, _ in opt_specs]
    ret_m = [mlp_k10[k]["aggregate"]["dev"]["retention"]["retained"]["mean"] * 100 for k, _ in opt_specs]
    ret_s = [mlp_k10[k]["aggregate"]["dev"]["retention"]["retained"]["sd"] * 100 for k, _ in opt_specs]

    fig = plt.figure(figsize=(14.4, 5.2))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.35, 1.05, 1.05], wspace=0.28)

    # (a) main mlp K=10 Dev Accuracy: Opt(theta0) vs Opt(T_10)
    ax_a = fig.add_subplot(gs[0, 0])
    w = 0.36
    b1 = ax_a.bar(x - w / 2, num_dev_m, width=w, yerr=num_dev_s, color=SLATE, alpha=0.88,
                  capsize=2.5, error_kw={"lw": 1.0, "ecolor": INK2},
                  label="Num only $Opt(\\theta_0)$", zorder=3)
    b2 = ax_a.bar(x + w / 2, l2n_dev_m, width=w, yerr=l2n_dev_s, color=BLUE, alpha=0.90,
                  capsize=2.5, error_kw={"lw": 1.0, "ecolor": INK2},
                  label="LLM$\\rightarrow$Num $Opt(T_{10}(\\theta_0))$", zorder=3)
    ax_a.axhline(t10_dev, color=YELLOW, ls="--", lw=1.7, zorder=4,
                 label=f"$T_{{10}}(\\theta_0)$ LLM only ({t10_dev:.3f})")
    for bar, m, sd in zip(b1, num_dev_m, num_dev_s):
        ax_a.text(bar.get_x() + bar.get_width() / 2 - 0.07, m + sd + 0.005, f"{m:.3f}",
                  ha="center", va="bottom", fontsize=6.2, color=INK2)
    for bar, m, sd in zip(b2, l2n_dev_m, l2n_dev_s):
        ax_a.text(bar.get_x() + bar.get_width() / 2 + 0.07, m + sd + 0.005, f"{m:.3f}",
                  ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=BLUE)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl in opt_specs], fontsize=8.0)
    ax_a.set_ylim(0.47, 0.768)
    ax_a.set_ylabel("Dev Accuracy (n = 872)")
    ax_a.set_title("(a) main mlp (K = 10): Dev Accuracy\nfrom $\\theta_0$ vs. $T_{10}(\\theta_0)$", loc="left")
    ax_a.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6, loc="upper right")

    # (b) main mlp K=10: Frozen Test Accuracy vs H3 Dev Retention
    ax_b = fig.add_subplot(gs[0, 1])
    opt_colors = [BLUE, RED, AQUA, PURPLE, ORANGE, "#c0392b"]
    for idx, (k, lbl) in enumerate(opt_specs):
        lbl_clean = lbl.replace("\n", " ")
        ax_b.errorbar(ret_m[idx], l2n_tst_m[idx], xerr=ret_s[idx], yerr=l2n_tst_s[idx],
                      fmt="o", ms=7.5, color=opt_colors[idx], ecolor=opt_colors[idx],
                      elinewidth=1.2, capsize=3, zorder=4, label=lbl_clean)
    ax_b.axhline(t10_test, color=YELLOW, ls="--", lw=1.5, zorder=2,
                 label=f"$T_{{10}}(\\theta_0)$ test ({t10_test:.3f})")

    # Hand-placed label offsets to guarantee zero overlap
    offsets_b = {
        "adamw": (-10, -15, "right"),
        "sgd_mom": (-8, 15, "right"),
        "l2sp_plain": (9, -8, "left"),
        "muon_w1": (-8, 10, "right"),
        "mezo_G1000": (-12, 18, "right"),
        "mezo_G5000_tklr": (6, -18, "left"),
    }
    for idx, (k, lbl) in enumerate(opt_specs):
        dx, dy, ha = offsets_b[k]
        lbl_clean = lbl.replace("\n", " ")
        ax_b.annotate(
            f"{lbl_clean}\n({l2n_tst_m[idx]:.3f})",
            xy=(ret_m[idx], l2n_tst_m[idx]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, fontweight="bold", color=opt_colors[idx], ha=ha, va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
        )
    ax_b.set_xlim(74, 100.5)
    ax_b.set_ylim(0.616, 0.682)
    ax_b.set_xlabel("H3 Dev Retention (%)")
    ax_b.set_ylabel("Frozen Test Accuracy (main, n = 1,821)")
    ax_b.set_title("(b) main mlp (K = 10): Frozen Test\nvs. H3 Retention Tradeoff", loc="left")

    # (c) logreg G=1,000 -> G=4,000 L2-SP Overfitting Control
    ax_c = fig.add_subplot(gs[0, 2])
    lr_opt = opt["logreg"]
    g_steps = [0, 1]
    g_labels = ["G = 1,000", "G = 4,000"]

    series = [
        ("adamw", "llm_then_num_acc", "dev", BLUE, "-", "o", "LLM$\\rightarrow$Num AdamW (dev)"),
        ("l2sp_plain", "llm_then_num_acc", "dev", AQUA, "-", "s", "LLM$\\rightarrow$Num L2-SP (dev)"),
        ("adamw", "llm_then_num_acc", "test", BLUE, "--", "o", "LLM$\\rightarrow$Num AdamW (test*)"),
        ("l2sp_plain", "llm_then_num_acc", "test", AQUA, "--", "s", "LLM$\\rightarrow$Num L2-SP (test*)"),
        ("adamw", "num_only_acc", "dev", SLATE, "-", "^", "Num only AdamW (dev)"),
        ("l2sp_plain", "num_only_acc", "dev", ORANGE, "-", "D", "Num only L2-SP (dev)"),
    ]
    for opt_k, acc_k, split, col, ls, mk, lbl in series:
        m1 = lr_opt["G=1000"][opt_k]["aggregate"][split][acc_k]["mean"]
        s1 = lr_opt["G=1000"][opt_k]["aggregate"][split][acc_k]["sd"]
        m4 = lr_opt["G=4000"][opt_k]["aggregate"][split][acc_k]["mean"]
        s4 = lr_opt["G=4000"][opt_k]["aggregate"][split][acc_k]["sd"]
        ax_c.errorbar(g_steps, [m1, m4], yerr=[s1, s4], color=col, ls=ls, marker=mk,
                      ms=5.5, lw=1.9, capsize=2.8, label=lbl, zorder=3)

    ax_c.set_xticks(g_steps)
    ax_c.set_xticklabels(g_labels, fontsize=8.8)
    ax_c.set_xlim(-0.22, 1.32)
    ax_c.set_ylim(0.630, 0.706)
    ax_c.set_ylabel("Accuracy (dev primary / test* expl.)")
    ax_c.set_title("(c) logreg G=1k$\\rightarrow$4k: L2-SP Prevents\nAdamW Overfitting", loc="left")
    ax_c.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=6.9, loc="lower left", ncol=2)

    fig.suptitle(
        "Optimizer Geometry on main mlp (K = 10, Incl. Backprop-Free MeZO) & logreg L2-SP Overfitting Control",
        fontsize=11.8, fontweight="bold", y=0.975, color=INK,
    )
    fig.subplots_adjust(top=0.84)
    out = FIGDIR / "ext_optimizers.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 6: attn640 Per-Tensor Write-vs-Read Parameter Modification Asymmetry
# ---------------------------------------------------------------------------
def plot_attn_tensor_asymmetry(forensics: dict) -> Path:
    tensors = ["E", "pos_emb", "W_Q", "W_K", "W_V", "b1", "W2", "b2"]
    sizes = {"E": 5128, "pos_emb": 192, "W_Q": 64, "W_K": 64, "W_V": 64, "b1": 8, "W2": 16, "b2": 2}
    td = forensics["aggregate"]["tensor_deltas"]

    transitions = [
        ("init_cum_k3", "LLM init ($T_3(\\theta_0) - \\theta_0$)", BLUE),
        ("l2n_k2_adamw_delta", "AdamW after LLM ($N_G(T_2) - T_2$)", SLATE),
        ("post_cum_k2", "Num $\\rightarrow$ LLM ($T_2(N_G) - N_G$)", ORANGE),
    ]

    x = np.arange(len(tensors))
    w = 0.24
    offsets = np.array([-1.12, 0.0, 1.12]) * w

    fig, ax = plt.subplots(figsize=(12.2, 5.4))
    for i, (key, label, color) in enumerate(transitions):
        pcts = [100.0 * td[key][t]["n_changed"]["mean"] / sizes[t] for t in tensors]
        sds = [100.0 * td[key][t]["n_changed"]["sd"] / sizes[t] for t in tensors]
        bars = ax.bar(
            x + offsets[i], pcts, width=w, yerr=sds, color=color, alpha=0.90,
            capsize=2.5, error_kw={"lw": 0.9, "ecolor": INK2}, label=label, zorder=3,
        )
        for t_name, b, m, sd in zip(tensors, bars, pcts, sds):
            stagger = 8.2 if (t_name == "b2" and i == 1) else 1.8
            y_txt = (m + sd + stagger) if m > 0 else 1.8
            lbl = "100%" if m >= 99.95 else f"{m:.1f}%"
            ax.text(
                b.get_x() + b.get_width() / 2, y_txt, lbl,
                ha="center", va="bottom", fontsize=6.5, fontweight="bold",
                color=color if color != SLATE else INK2,
            )

    # Highlight zero internal edits in Num -> LLM across W_Q, W_K, W_V, b1
    ax.axvspan(1.55, 5.45, color="#fff5ee", alpha=0.65, zorder=0)
    ax.text(
        3.5, 136.0,
        "0.0% edited in Num $\\rightarrow$ LLM across all 16 rounds (8/8 seeds) on $W_Q, W_K, W_V, b_1$\n"
        "(pos_emb touched in 2/8 seeds = 25.0%)",
        ha="center", va="top", fontsize=8.1, fontweight="bold", color="#b84a10",
        bbox=dict(boxstyle="round,pad=0.30", fc="white", ec=ORANGE, lw=0.9, alpha=0.95),
        zorder=5,
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}\n({sizes[t]:,})" for t in tensors], fontsize=8.8)
    ax.set_ylim(0, 142)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel(r"Mean Parameters Modified ($|\Delta| > 10^{-6}$, %)")
    ax.set_title(
        "attn640 Write-vs-Read Asymmetry Across All 8 Tensors (5,538 Params, Seeds 0–7)",
        loc="left", fontsize=11.4, pad=28,
    )
    ax.legend(
        frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.4,
        loc="upper left", bbox_to_anchor=(0.0, 1.09), ncol=3,
    )
    out = FIGDIR / "ext_attn_tensor_asymmetry.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 7: Trajectory Alignment, Optimizer Survival & H2 Net Repair
# ---------------------------------------------------------------------------
def _compute_h2_net_per_seed() -> list[dict]:
    """Compute H2 (Num -> LLM minus Num only) net errors fixed per seed across rungs."""
    sys.path.insert(0, str(ROOT))
    import pandas as pd
    from src import attn_model, data
    from src.model import evaluate

    d = data.load(include_test=True)
    test_texts = pd.read_csv(ROOT / "data" / "processed" / "test_HIDDEN.csv").text.tolist()
    vocab = attn_model.build_vocab(d["features"], d["pool_text"], n_words=640)
    Xt_att, Mt_att = attn_model.encode(test_texts, vocab)

    specs = [
        ("ext_scale_logreg_gemini-4-neon", "logreg", [0, 1, 2, 3, 4], 2, "logreg\n(K=2, n=5)"),
        ("main", "mlp", [0, 1, 2, 3, 4], 10, "mlp Claude\n(K=10, n=5)"),
        ("pilot_gemini-4-neon", "mlp", [100, 101, 102], 2, "mlp Neon\n(K=2, n=3)"),
        ("ext_scale_deepmlp_gemini-4-neon", "deepmlp", list(range(8)), 2, "deepmlp\n(K=2, n=8)"),
        ("ext_scale_attn640_gemini-4-neon", "attn640", list(range(8)), 2, "attn640\n(K=2, n=8)"),
    ]
    rows = []
    for folder, arch, seeds, k, label in specs:
        fn_sum = RESULTS / folder / ("summary_with_test.json" if folder == "main" else "summary_dev.json")
        sjson = load_json(str(fn_sum.relative_to(RESULTS)))
        fb_nets, dv_nets, ts_nets = [], [], []
        for s in seeds:
            fl = sjson["per_seed"][str(s)]["flips"]
            fb_nets.append(fl["feedback"]["num_only->num_then_llm"]["net"])
            dv_nets.append(fl["dev"]["num_only->num_then_llm"]["net"])
            ng = dict(np.load(RESULTS / folder / f"seed{s}" / "num_only.npz"))
            tng = dict(np.load(RESULTS / folder / f"seed{s}" / "llm_after_num" / f"round{k:02d}_params.npz"))
            if arch == "attn640":
                p1 = evaluate(ng, Xt_att, d["y_test"], M=Mt_att, arch=arch)["pred"]
                p2 = evaluate(tng, Xt_att, d["y_test"], M=Mt_att, arch=arch)["pred"]
            else:
                p1 = evaluate(ng, d["X_test"], d["y_test"], arch=arch)["pred"]
                p2 = evaluate(tng, d["X_test"], d["y_test"], arch=arch)["pred"]
            c1 = (p1 == d["y_test"])
            c2 = (p2 == d["y_test"])
            ts_nets.append(int((~c1 & c2).sum()) - int((c1 & ~c2).sum()))
        rows.append({
            "label": label,
            "fb": mean_sd(fb_nets),
            "dev": mean_sd(dv_nets),
            "test": mean_sd(ts_nets),
        })
    return rows


def plot_trajectory_and_survival(traj: dict, micro: dict) -> Path:
    main_run = next(r for r in traj["runs"] if r["name"] == "main")
    by_rd = main_run["aggregate"]["rounds_init"]["by_round"]
    rounds = [r["round"] for r in by_rd]

    fig = plt.figure(figsize=(15.0, 5.2))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.15, 1.15], wspace=0.28)

    # (a) Per-round cosine alignment on main (K=10)
    ax_a = fig.add_subplot(gs[0, 0])
    align_specs = [
        ("cos_feedback_full", "vs. $-\\nabla L_{\\mathrm{fb}}$ (n=128)", BLUE, "-o"),
        ("cos_pool_full", "vs. $-\\nabla L_{\\mathrm{pool}}$ (n=2,048)", SLATE, "--s"),
        ("cos_dev_full", "vs. $-\\nabla L_{\\mathrm{dev}}$ (n=872)", ORANGE, "-.^"),
    ]
    for key, lbl, col, fmt_str in align_specs:
        ms = [r[key]["mean"] for r in by_rd]
        sds = [r[key]["sd"] for r in by_rd]
        ax_a.errorbar(rounds, ms, yerr=sds, fmt=fmt_str, color=col, ms=4.5, lw=1.7,
                      capsize=2.2, label=lbl, zorder=3)
    ax_a.axhline(0.0, color=INK2, lw=1.0, ls=":", zorder=2)
    ax_a.set_xticks(rounds)
    ax_a.set_ylim(-0.08, 0.24)
    ax_a.set_xlabel("Editing Round k (Claude main, K = 10)")
    ax_a.set_ylabel("Cosine Alignment $\\cos(\\Delta\\theta_k, -\\nabla L)$")
    ax_a.set_title("(a) Per-Round Gradient Alignment\n(Accepted Patches, LLM only)", loc="left")
    ax_a.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6, loc="upper right")

    # (b) Post-training W1 unit survival (AdamW vs SGD+Momentum, main K=10)
    ax_b = fig.add_subplot(gs[0, 1])
    b3_k10 = micro["block3_sgd_vs_adamw"]["results"]["K=10"]["aggregate_all5"]
    groups = [
        ("adamw", "w1_top2", "AdamW\nTop-2", BLUE),
        ("adamw", "w1_rest14", "AdamW\nOther-14", AQUA),
        ("sgd_mom", "w1_top2", "SGD+Mom\nTop-2", RED),
        ("sgd_mom", "w1_rest14", "SGD+Mom\nOther-14", ORANGE),
    ]
    xb = np.arange(len(groups))
    wb = 0.36
    cos_m = [b3_k10[opt]["survival"][f"{grp}_cos_mean"]["mean"] for opt, grp, _, _ in groups]
    cos_s = [b3_k10[opt]["survival"][f"{grp}_cos_mean"]["sd"] for opt, grp, _, _ in groups]
    nrm_m = [b3_k10[opt]["survival"][f"{grp}_norm_ratio_mean"]["mean"] for opt, grp, _, _ in groups]
    nrm_s = [b3_k10[opt]["survival"][f"{grp}_norm_ratio_mean"]["sd"] for opt, grp, _, _ in groups]

    b_cos = ax_b.bar(xb - wb / 2, cos_m, width=wb, yerr=cos_s, color=BLUE, alpha=0.88,
                     capsize=2.4, error_kw={"lw": 0.9, "ecolor": INK2}, label="$W_1$ Cosine Similarity", zorder=3)
    b_nrm = ax_b.bar(xb + wb / 2, nrm_m, width=wb, yerr=nrm_s, color=AQUA, alpha=0.88,
                     capsize=2.4, error_kw={"lw": 0.9, "ecolor": INK2}, label="Post / Pre $W_1$ Norm Ratio", zorder=3)
    ax_b.axhline(1.0, color=INK2, ls="--", lw=1.1, zorder=2, label="1.0x preserved reference")
    for b, m, sd in zip(b_cos, cos_m, cos_s):
        ax_b.text(b.get_x() + b.get_width() / 2, m + sd + 0.04, f"{m:.2f}",
                  ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=BLUE)
    for b, m, sd in zip(b_nrm, nrm_m, nrm_s):
        ax_b.text(b.get_x() + b.get_width() / 2, m + sd + 0.04, f"{m:.2f}x",
                  ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#007f66")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, _, lbl, _ in groups], fontsize=8.0)
    ax_b.set_ylim(0, 2.75)
    ax_b.set_ylabel("Cosine Similarity / Norm Ratio")
    ax_b.set_title("(b) Unit Survival Under AdamW vs. SGD+Mom\n(main mlp, K = 10, n = 5)", loc="left")
    ax_b.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.5, loc="upper right")

    # (c) H2 post-training net errors fixed per seed across rungs
    ax_c = fig.add_subplot(gs[0, 2])
    h2_rows = _compute_h2_net_per_seed()
    xc = np.arange(len(h2_rows))
    wc = 0.25
    split_specs = [
        ("fb", "Feedback (n=128)", ORANGE),
        ("dev", "Dev (n=872)", BLUE),
        ("test", "Test / Test* (n=1,821)", SLATE),
    ]
    for j, (sp, lbl, col) in enumerate(split_specs):
        ms = [r[sp][0] for r in h2_rows]
        sds = [r[sp][1] for r in h2_rows]
        bars = ax_c.bar(xc + (j - 1) * wc, ms, width=wc, yerr=sds, color=col, alpha=0.88,
                        capsize=2.0, error_kw={"lw": 0.8, "ecolor": INK2}, label=lbl, zorder=3)
        for b, m, sd in zip(bars, ms, sds):
            y_txt = m + sd + 0.7 if m >= 0 else m - sd - 0.7
            va = "bottom" if m >= 0 else "top"
            dx_txt = -0.04 if j == 1 and abs(m) < 2.0 else (0.04 if j == 2 and abs(m) < 4.0 else 0.0)
            ax_c.text(b.get_x() + b.get_width() / 2 + dx_txt, y_txt, f"{m:+.1f}",
                      ha="center", va=va, fontsize=6.2, fontweight="bold", color=col if col != SLATE else INK2)
    ax_c.axhline(0.0, color=INK2, lw=1.0, zorder=2)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([r["label"] for r in h2_rows], fontsize=7.5)
    ax_c.set_ylim(-11.0, 34.0)
    ax_c.set_ylabel("Net Errors Fixed / Seed (corr $-$ intr)")
    ax_c.set_title("(c) H2 Post-Training Net Repair per Seed\n(Feedback Repair vs. Held-Out Churn)", loc="left")
    ax_c.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.3, loc="upper left")

    fig.suptitle(
        "LLM Edits Are Orthogonal to Gradients, Require Adaptive Preconditioning to Survive, and Overfit Post-Training",
        fontsize=11.6, fontweight="bold", y=1.02, color=INK,
    )
    out = FIGDIR / "ext_trajectory_and_survival.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description="Generate extension plots in figures/.")
    p.add_argument(
        "--only",
        nargs="+",
        choices=["scaling", "random", "low_data", "circuit", "optimizers", "asymmetry", "trajectory", "diagrams"],
        help="Optional subset of figure builders to run.",
    )
    args = p.parse_args()
    only = set(args.only) if args.only else None

    FIGDIR.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    if only is None or (only & {"scaling", "trajectory"}):
        traj = load_json("ext_trajectories/summary.json")
    if only is None or (only & {"scaling", "low_data"}):
        low_data = load_json("ext_low_data/summary.json")
    if only is None or "scaling" in only:
        outputs.append(plot_scaling_ladder(traj, low_data))
    if only is None or "random" in only:
        rb = load_json("ext_random_baselines/summary.json")
        outputs.append(plot_random_baselines(rb))
    if only is None or "low_data" in only:
        outputs.append(plot_low_data_curve(low_data))
    if only is None or "circuit" in only:
        probe = load_json("ext_scale_attn640_gemini-4-neon/circuit_probe.json")
        micro = load_json("final_micro_checks.json")
        outputs.append(plot_attn_circuit_probe(probe, micro))
    if only is None or "optimizers" in only:
        opt = load_json("ext_optimizers/summary.json")
        if "traj" not in locals():
            traj = load_json("ext_trajectories/summary.json")
        outputs.append(plot_optimizers(opt, traj))
    if only is None or "asymmetry" in only:
        forensics = load_json("ext_scale_attn640_gemini-4-neon/forensics.json")
        outputs.append(plot_attn_tensor_asymmetry(forensics))
    if only is None or "trajectory" in only:
        if "micro" not in locals():
            micro = load_json("final_micro_checks.json")
        outputs.append(plot_trajectory_and_survival(traj, micro))
    if only is None or "diagrams" in only:
        outputs.extend(generate_all_diagrams())

    from PIL import Image
    for p in outputs:
        assert p.exists(), f"Missing output: {p}"
        size_bytes = p.stat().st_size
        assert size_bytes > 0, f"Empty output: {p}"
        with Image.open(p) as im:
            w, h = im.size
        print(f"{p.relative_to(ROOT)}: {w}x{h} px, {size_bytes:,} bytes")

    all_pngs = sorted(FIGDIR.glob("*.png"))
    assert all_pngs, "No PNG files found in figures/"
    for p in all_pngs:
        assert p.stat().st_size > 0, f"Empty PNG in figures/: {p}"
    print(f"Verified all {len(all_pngs)} PNG files in figures/ are non-empty.")


if __name__ == "__main__":
    main()
