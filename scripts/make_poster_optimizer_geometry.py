"""Generate poster-scale 2-panel optimizer geometry figure (PNG 300 DPI + vector PDF)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "figures"

BLUE = "#257de0"
BLUE_DARK = "#12427a"
ORANGE = "#f47230"
ORANGE_DARK = "#c44d12"
RED = "#d63031"
GRAY = "#636e72"
GRAY_DARK = "#2d3436"
INK = "#191919"
INK2 = "#444444"
GRID = "#e2e5ea"
AXIS = "#a8adb5"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11.5,
    "axes.titlesize": 15.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 13.0,
    "axes.labelweight": "bold",
    "axes.edgecolor": AXIS,
    "axes.linewidth": 1.0,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linestyle": "--",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.24,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_json(rel: str) -> dict:
    with open(RESULTS / rel, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    micro = load_json("final_micro_checks.json")
    traj = load_json("ext_trajectories/summary.json")
    opt34 = load_json("ext_optimizers_r3_r4/summary.json")

    b3_k10 = micro["block3_sgd_vs_adamw"]["results"]["K=10"]["aggregate_all5"]
    main_traj = next(r for r in traj["runs"] if r["name"] == "main")
    lex = main_traj["aggregate"]["lexicon_survival"]
    assert abs(lex["top2_norm_ratio"]["mean"] - b3_k10["adamw"]["survival"]["w1_top2_norm_ratio_mean"]["mean"]) < 1e-9
    assert abs(lex["top2_cos_mean"]["mean"] - b3_k10["adamw"]["survival"]["w1_top2_cos_mean"]["mean"]) < 1e-9

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(14.8, 6.0),
        gridspec_kw={"width_ratios": [1.03, 1.05], "wspace": 0.27},
    )
    fig.subplots_adjust(top=0.72, bottom=0.13)

    # ------------------------------------------------------------------
    # Panel (a): Unit Survival on R2 Claude (AdamW vs. SGD+Mom)
    # ------------------------------------------------------------------
    groups = [
        ("adamw", "w1_top2", "AdamW\nTop-2 (Edited)"),
        ("adamw", "w1_rest14", "AdamW\nOther 14"),
        ("sgd_mom", "w1_top2", "SGD+Mom\nTop-2 (Edited)"),
        ("sgd_mom", "w1_rest14", "SGD+Mom\nOther 14"),
    ]
    x = np.arange(len(groups))
    w = 0.34
    gap = 0.02

    norm_m = [b3_k10[opt]["survival"][f"{grp}_norm_ratio_mean"]["mean"] for opt, grp, _ in groups]
    norm_s = [b3_k10[opt]["survival"][f"{grp}_norm_ratio_mean"]["sd"] for opt, grp, _ in groups]
    cos_m = [b3_k10[opt]["survival"][f"{grp}_cos_mean"]["mean"] for opt, grp, _ in groups]
    cos_s = [b3_k10[opt]["survival"][f"{grp}_cos_mean"]["sd"] for opt, grp, _ in groups]

    ax_a.axvspan(-0.58, 1.5, color="#f6f9fd", alpha=0.75, zorder=0)
    ax_a.axvspan(1.5, 3.58, color="#fdf6f6", alpha=0.65, zorder=0)
    ax_a.axvline(1.5, color=AXIS, ls=":", lw=1.2, zorder=1)

    bars_norm = ax_a.bar(
        x - (w / 2 + gap), norm_m, width=w, yerr=norm_s, color=ORANGE, alpha=0.90,
        capsize=4.0, error_kw={"lw": 1.3, "ecolor": INK2},
        label="Final / Initial Norm Ratio", zorder=3,
    )
    bars_cos = ax_a.bar(
        x + (w / 2 + gap), cos_m, width=w, yerr=cos_s, color=BLUE, alpha=0.90,
        capsize=4.0, error_kw={"lw": 1.3, "ecolor": INK2},
        label="Cosine Similarity", zorder=3,
    )
    ax_a.axhline(1.0, color=GRAY_DARK, ls="--", lw=1.4, zorder=2, label="1.0x reference")

    for i, (b, m, sd) in enumerate(zip(bars_norm, norm_m, norm_s)):
        dx = -0.02 if i == 0 else 0.0
        ax_a.text(
            b.get_x() + b.get_width() / 2 + dx, m + sd + 0.05, f"{m:.2f}x",
            ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=ORANGE_DARK, zorder=5,
        )
    for i, (b, m, sd) in enumerate(zip(bars_cos, cos_m, cos_s)):
        dx = 0.02 if i == 0 else 0.0
        ax_a.text(
            b.get_x() + b.get_width() / 2 + dx, m + sd + 0.05, f"{m:.2f}",
            ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=BLUE_DARK, zorder=5,
        )

    # Callout annotations positioned cleanly inside axes and clear of legend/ticks
    ax_a.annotate(
        "AdamW ($1/\\sqrt{v_t}$): locks edited\nlexicon, adapts random units",
        xy=(0.0, 1.24), xytext=(-0.45, 2.86),
        ha="left", va="center", fontsize=10.4, fontweight="bold", color=BLUE_DARK,
        bbox=dict(boxstyle="round,pad=0.30", fc="white", ec=BLUE, lw=1.2, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45",
                        color=BLUE_DARK, lw=1.5, connectionstyle="arc3,rad=0.18", shrinkB=6),
        zorder=6,
    )
    ax_a.annotate(
        "SGD+Mom: crushes edited\nlexicon to 0.21x",
        xy=(2.0 - (w / 2 + gap), 0.44), xytext=(2.52, 1.52),
        ha="center", va="center", fontsize=10.6, fontweight="bold", color=RED,
        bbox=dict(boxstyle="round,pad=0.30", fc="white", ec=RED, lw=1.2, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45",
                        color=RED, lw=1.5, connectionstyle="arc3,rad=-0.18", shrinkB=6),
        zorder=6,
    )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, _, lbl in groups], fontsize=11.5, fontweight="bold")
    ax_a.set_xlim(-0.58, 3.58)
    ax_a.set_ylim(0.0, 3.25)
    ax_a.set_ylabel("Norm Ratio / Cosine Similarity")
    ax_a.set_title("(a) Unit Survival on R2 Claude\n(Why AdamW Works & SGD+Mom Fails)", loc="left", pad=10)
    ax_a.grid(axis="x", visible=False)
    ax_a.legend(
        frameon=True, facecolor="white", edgecolor=GRID, fontsize=10.4,
        loc="upper right",
    )

    # ------------------------------------------------------------------
    # Panel (b): Accuracy Gain vs. Prior Retention Across R3 & R4
    # ------------------------------------------------------------------
    ax_b.axhspan(0.0, 3.25, color="#f4f8fd", alpha=0.65, zorder=0)
    ax_b.axhline(0.0, color=GRAY_DARK, ls="--", lw=1.6, zorder=2)
    ax_b.text(72.35, 0.14, "↑ Beats Edit only", fontsize=10.2, color=GRAY_DARK, fontweight="bold", va="bottom")
    ax_b.text(72.35, -0.18, "↓ Hurts Edit only", fontsize=10.2, color=GRAY, fontweight="bold", va="top")

    path_specs = [
        ("r3_gemini", BLUE, "--", 2.6, "R3 Gemini", (82.0, 1.32), "right"),
        ("r4_gemini", BLUE, "-", 3.2, "R4 Gemini", (85.0, 2.52), "right"),
        ("r3_astra", RED, "--", 2.6, "R3 Astra", (87.2, 0.80), "left"),
        ("r4_astra", RED, "-", 3.2, "R4 Astra", (93.0, 1.38), "left"),
    ]
    node_opts = [
        ("sgd_mom", RED, "s", 9.5),
        ("adamw", BLUE, "o", 10.0),
        ("muon_all2d", BLUE_DARK, "D", 10.2),
    ]

    for ckey, line_col, ls, lw, clbl, lbl_xy, lbl_ha in path_specs:
        c = opt34["cohorts"][ckey]["opts"]
        xs = [c[ok]["h3_ret_test"]["mean"] * 100.0 for ok, _, _, _ in node_opts]
        ys = [c[ok]["gap_l2n_edit_test"]["mean"] * 100.0 for ok, _, _, _ in node_opts]
        ax_b.plot(xs, ys, color=line_col, ls=ls, lw=lw, alpha=0.88, zorder=3)
        for i in range(2):
            ax_b.annotate(
                "", xy=(xs[i + 1], ys[i + 1]), xytext=(xs[i], ys[i]),
                arrowprops=dict(arrowstyle="-|>,head_width=0.26,head_length=0.40",
                                color=line_col, lw=0.0, shrinkA=8, shrinkB=8, alpha=0.92),
                zorder=4,
            )
        for (_, ncol, mk, ms), xv, yv in zip(node_opts, xs, ys):
            ax_b.plot(xv, yv, marker=mk, ms=ms, ls="None", color=ncol, mec="white", mew=1.3, zorder=5)
        ax_b.text(
            lbl_xy[0], lbl_xy[1], clbl, fontsize=11.5, fontweight="bold",
            color=line_col, ha=lbl_ha, va="center", zorder=6,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.80),
        )

    c_handles = [
        Line2D([0], [0], color=BLUE, ls="--", lw=2.6, label="R3 Gemini"),
        Line2D([0], [0], color=BLUE, ls="-", lw=3.2, label="R4 Gemini"),
        Line2D([0], [0], color=RED, ls="--", lw=2.6, label="R3 Astra"),
        Line2D([0], [0], color=RED, ls="-", lw=3.2, label="R4 Astra"),
    ]
    ax_b.legend(
        handles=c_handles, frameon=True, facecolor="white", edgecolor=GRID,
        fontsize=11.0, loc="lower right",
        title="■ SGD → ● AdamW → ◆ Muon", title_fontsize=11.0,
    )
    ax_b.set_xlim(71.8, 97.5)
    ax_b.set_ylim(-2.95, 3.05)
    ax_b.set_xlabel("H3 Test† Retention (%)")
    ax_b.set_ylabel("Training Gain Over Edit Only (pp)")
    ax_b.set_title("(b) Accuracy Gain vs. Prior Retention Across R3 & R4\n(SGD → AdamW → Muon)", loc="left", pad=10)

    fig.suptitle(
        "Why Optimizer Geometry Controls LLM-Edit Survival",
        fontsize=19.0, fontweight="bold", y=0.965, color=INK,
    )
    fig.text(
        0.5, 0.878,
        "Adaptive/spectral updates (AdamW, Muon) preserve high-norm edited units while adapting untouched weights; isotropic SGD+Mom erases the edited basis.",
        ha="center", va="center", fontsize=12.5, color=INK2,
    )

    OUT.mkdir(parents=True, exist_ok=True)
    png_out = OUT / "poster_optimizer_geometry.png"
    pdf_out = OUT / "poster_optimizer_geometry.pdf"
    fig.savefig(png_out, dpi=300)
    fig.savefig(pdf_out)
    plt.close(fig)
    print(f"Saved {png_out} and {pdf_out}")


if __name__ == "__main__":
    main()
