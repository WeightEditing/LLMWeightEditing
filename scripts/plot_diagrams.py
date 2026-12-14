"""Generate experiment-structure and probe-architecture diagrams (300 DPI) in figures/.

Outputs:
  - figures/fig_pipeline_orders.png
  - figures/fig_scaling_and_probes.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIGDIR = ROOT / "figures"

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
YELLOW = "#f2a600"
PURPLE = "#7c5cbf"
RED = "#d63031"
SLATE = "#636e72"
INK = "#191919"
INK2 = "#4a4a4a"
BORDER = "#cfd8dc"


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    fc: str = "#f8fafc",
    ec: str = BORDER,
    lw: float = 1.4,
    title_color: str = INK,
    body_color: str = INK2,
    title_fs: float = 9.0,
    body_fs: float = 7.6,
    pad: float = 0.008,
    zorder: int = 3,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.016",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if body:
        ax.text(
            cx,
            y + h * 0.68,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            y + h * 0.31,
            body,
            ha="center",
            va="center",
            fontsize=body_fs,
            color=body_color,
            linespacing=1.28,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            cx,
            y + h / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=title_color,
            linespacing=1.25,
            zorder=zorder + 1,
        )
    return patch


def _arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = INK2,
    lw: float = 1.5,
    ls: str = "-",
    rad: float = 0.0,
    label: str = "",
    lx_off: float = 0.0,
    ly_off: float = 0.0,
    label_fs: float = 7.3,
    label_color: str | None = None,
    zorder: int = 4,
):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)
    if label:
        mx = (x1 + x2) / 2.0 + lx_off
        my = (y1 + y2) / 2.0 + ly_off
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=label_fs,
            fontweight="bold",
            color=label_color or color,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88),
            zorder=zorder + 1,
        )


def plot_pipeline_orders() -> Path:
    fig = plt.figure(figsize=(14.0, 8.2))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.92])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    fig.suptitle(
        "Experimental Protocol: Stateless Editing Loop, Four Paired Update Orders & Matched-K Evaluation",
        fontsize=12.6,
        fontweight="bold",
        y=0.975,
        color=INK,
    )

    # ------------------------------------------------------------------
    # Top-left container: Data Splits & Stateless Editor Round Loop
    # ------------------------------------------------------------------
    p1 = FancyBboxPatch(
        (0.015, 0.24), 0.355, 0.72,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor="#fbfcfd", edgecolor="#d0d7de", linewidth=1.2, zorder=1,
    )
    ax.add_patch(p1)
    ax.text(0.03, 0.94, "(a) Data Splits & Stateless Round Loop T_K",
            fontsize=10.2, fontweight="bold", color=INK, va="top")

    # Data splits strip
    _box(
        ax, 0.032, 0.805, 0.32, 0.105,
        "SST-2 Binary Splits (Root Labels 0-1 vs 3-4)",
        "Pool N=2,048 (incl. Feedback n=128) | Dev n=872 (primary)\nMain Test n=1,821 (frozen) | Post-Freeze test* n=1,821 (expl.)",
        fc="#eef4fc", ec=BLUE, lw=1.2, title_fs=8.4, body_fs=7.1,
    )

    # Stateless round loop (4 vertical steps)
    _box(
        ax, 0.038, 0.655, 0.308, 0.095,
        "1. Prompt Assembly (src/editor.py)",
        "Current weights (3 d.p.) + fb CE/acc + <=16 fb errors\n+ 1-line round history (optional MCP calc/calcdot/numpy)",
        fc="#ffffff", ec=SLATE, lw=1.1, title_fs=8.3, body_fs=7.0,
    )
    _box(
        ax, 0.038, 0.525, 0.308, 0.085,
        "2. Stateless Editor Call (No Files / No Shell)",
        "Claude Opus 5.5 (high) or Gemini 4 Neon (medium)\nFresh context every round; sees only prompt (+ tool output)",
        fc="#fff8eb", ec=YELLOW, lw=1.2, title_fs=8.3, body_fs=7.0,
    )
    _box(
        ax, 0.038, 0.395, 0.308, 0.085,
        "3. Patch Parse & Single Feedback Check",
        "JSON ops (set/add/scale; batch tokens on attn640 E)\nEvaluated once on the 128 feedback sentences",
        fc="#ffffff", ec=SLATE, lw=1.1, title_fs=8.3, body_fs=7.0,
    )
    _box(
        ax, 0.038, 0.265, 0.308, 0.085,
        "4. Strict Acceptance Rule (Round k = 1..K)",
        "Keep patch iff fb CE_cand < fb CE_before\nRejected/invalid patches keep old weights and use the round",
        fc="#eefaf6", ec=AQUA, lw=1.2, title_fs=8.3, body_fs=7.0,
    )

    _arrow(ax, 0.192, 0.800, 0.192, 0.755, color=BLUE, lw=1.3)
    _arrow(ax, 0.192, 0.650, 0.192, 0.615, color=INK2, lw=1.3)
    _arrow(ax, 0.192, 0.520, 0.192, 0.485, color=INK2, lw=1.3)
    _arrow(ax, 0.192, 0.390, 0.192, 0.355, color=INK2, lw=1.3)
    # Loopback arrow on right margin of panel (a)
    _arrow(
        ax, 0.350, 0.308, 0.350, 0.702,
        color=AQUA, lw=1.4, ls="--", rad=-0.28,
        label="Next\nround", lx_off=-0.024, ly_off=0.0, label_fs=6.8,
    )

    # ------------------------------------------------------------------
    # Top-right container: Four Paired Conditions from Shared theta0
    # ------------------------------------------------------------------
    p2 = FancyBboxPatch(
        (0.390, 0.24), 0.595, 0.72,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor="#fbfcfd", edgecolor="#d0d7de", linewidth=1.2, zorder=1,
    )
    ax.add_patch(p2)
    ax.text(0.405, 0.94, "(b) Four Paired Conditions per Seed & Checkpoints",
            fontsize=10.2, fontweight="bold", color=INK, va="top")

    # Shared theta0 box
    _box(
        ax, 0.410, 0.545, 0.105, 0.130,
        "Shared\ntheta0",
        "Random init\nper seed\n(~0.50 acc)",
        fc="#f1f3f5", ec=SLATE, lw=1.6, title_fs=9.2, body_fs=7.2,
    )

    # Four rows of conditions (y centers: 0.845, 0.700, 0.505, 0.360)
    # Row 1: Num only
    _box(
        ax, 0.595, 0.810, 0.180, 0.085,
        "Num only: N_G(theta0)",
        "Fresh AdamW (G=1,000, batch 64)\nDeterministic per seed",
        fc="#f3f4f6", ec=SLATE, lw=1.3, title_fs=8.5, body_fs=7.1,
    )
    _box(
        ax, 0.815, 0.810, 0.150, 0.085,
        "Baseline Endpoint",
        "Logged at step 100\n& step 1,000",
        fc="#ffffff", ec=SLATE, lw=1.1, title_fs=8.2, body_fs=7.1,
    )
    _arrow(ax, 0.518, 0.655, 0.590, 0.850, color=SLATE, lw=1.6, label="N_G", lx_off=-0.01, ly_off=0.02)
    _arrow(ax, 0.780, 0.852, 0.810, 0.852, color=SLATE, lw=1.4)

    # Row 2: LLM only
    _box(
        ax, 0.595, 0.665, 0.180, 0.085,
        "LLM only: T_K(theta0)",
        "K rounds from theta0 (0 grads)\nSaves round01..round0K",
        fc="#fff8eb", ec=YELLOW, lw=1.4, title_fs=8.5, body_fs=7.1,
    )
    _box(
        ax, 0.815, 0.665, 0.150, 0.085,
        "Standalone Edits",
        "Peaks K=1-3;\nfb overfit by K=10",
        fc="#ffffff", ec=YELLOW, lw=1.1, title_fs=8.2, body_fs=7.1,
    )
    _arrow(ax, 0.520, 0.630, 0.590, 0.705, color=YELLOW, lw=1.7, label="T_K", ly_off=0.022)
    _arrow(ax, 0.780, 0.707, 0.810, 0.707, color=YELLOW, lw=1.4)

    # Row 3: LLM -> Num (reuses T_K(theta0))
    _box(
        ax, 0.595, 0.495, 0.180, 0.095,
        "LLM -> Num: N_G(T_K(theta0))",
        "Fresh AdamW from T_K(theta0)\nStep-100 jump + G=1,000",
        fc="#eef4fc", ec=BLUE, lw=1.7, title_fs=8.5, body_fs=7.1,
    )
    _box(
        ax, 0.815, 0.495, 0.150, 0.095,
        "H1 & H3 Tests",
        "Best final accuracy;\nm x lr (m=1, 0.1, 0.01)",
        fc="#eef4fc", ec=BLUE, lw=1.3, title_fs=8.2, body_fs=7.1,
    )
    _arrow(
        ax, 0.685, 0.660, 0.685, 0.595,
        color=BLUE, lw=1.8, label="Fresh N_G", lx_off=-0.044, ly_off=0.0, label_fs=7.2,
    )
    _arrow(ax, 0.780, 0.542, 0.810, 0.542, color=BLUE, lw=1.6)

    # Row 4: Num -> LLM (uses N_G(theta0))
    _box(
        ax, 0.595, 0.340, 0.180, 0.095,
        "Num -> LLM: T_K(N_G(theta0))",
        "K rounds starting at N_G(theta0)\nFixes fb errors after training",
        fc="#fff3ed", ec=ORANGE, lw=1.5, title_fs=8.5, body_fs=7.1,
    )
    _box(
        ax, 0.815, 0.340, 0.150, 0.095,
        "H2 Repair Check",
        "Fixes fb errors;\ncollaterals cancel on test",
        fc="#ffffff", ec=ORANGE, lw=1.1, title_fs=8.2, body_fs=7.1,
    )
    _arrow(
        ax, 0.518, 0.575, 0.590, 0.390,
        color=ORANGE, lw=1.6, label="N_G then T_K", lx_off=-0.025, ly_off=-0.032, label_fs=7.1,
    )
    _arrow(ax, 0.780, 0.387, 0.810, 0.387, color=ORANGE, lw=1.4)

    # Matched-K ordering rule banner inside panel (b)
    _box(
        ax, 0.410, 0.255, 0.555, 0.062,
        "Strictly Matched-K Ordering Gap:  Delta_s = Acc(T_K(N_G(theta0))) - Acc(N_G(T_K(theta0)))",
        "Main: K=10 (plus K=1,2,3 slices).  Extensions (Rungs 1, 2b, 3, 4): primary Delta_s at matched K=2 (round02 replay); round03 (K=3) reported separately.",
        fc="#f3efff", ec=PURPLE, lw=1.2, title_fs=8.1, body_fs=7.0,
    )

    # ------------------------------------------------------------------
    # Bottom container: Matched Controls & Evaluation Conventions
    # ------------------------------------------------------------------
    p3 = FancyBboxPatch(
        (0.015, 0.025), 0.970, 0.185,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor="#fbfcfd", edgecolor="#d0d7de", linewidth=1.2, zorder=1,
    )
    ax.add_patch(p3)
    ax.text(0.03, 0.195, "(c) Built-in Controls, Four-Axis Budgets & Split Conventions",
            fontsize=10.0, fontweight="bold", color=INK, va="top")

    ctrl_w = 0.222
    ctrl_y = 0.042
    ctrl_h = 0.118
    _box(
        ax, 0.030, ctrl_y, ctrl_w, ctrl_h,
        "Sparse Perturbation Control",
        "1% of params, sigma=1.0\nSame K & fb CE filter\nFrom theta0 and N_G(theta0)",
        fc="#ffffff", ec=SLATE, lw=1.1, title_fs=8.1, body_fs=7.0,
    )
    _box(
        ax, 0.268, ctrl_y, ctrl_w, ctrl_h,
        "Wall-Clock AdamW Control",
        "<=50k steps in editing wall time\nReports unstopped 50k overfit\nAND dev-CE early stop g*",
        fc="#ffffff", ec=SLATE, lw=1.1, title_fs=8.1, body_fs=7.0,
    )
    _box(
        ax, 0.506, ctrl_y, ctrl_w, ctrl_h,
        "Four-Axis Compute Accounting",
        "1) Target fwd equiv (incl. sandbox)\n2) Editor output+thinking tokens\n3) USD cost   4) Wall-clock s",
        fc="#ffffff", ec=SLATE, lw=1.1, title_fs=8.1, body_fs=7.0,
    )
    _box(
        ax, 0.744, ctrl_y, ctrl_w, ctrl_h,
        "Statistical & Split Discipline",
        "Main test (n=1,821): frozen protocol\nExtensions: dev primary, test* expl.\nPaired McNemar + sign-flip p",
        fc="#eefaf6", ec=AQUA, lw=1.1, title_fs=8.1, body_fs=7.0,
    )

    out = FIGDIR / "fig_pipeline_orders.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_scaling_and_probes() -> Path:
    fig = plt.figure(figsize=(14.4, 9.2))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.92])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    fig.suptitle(
        "Extension Architecture: Scaling Ladder (Rungs 1-4), attn640 Circuit Probes & Zero-Dollar Mechanism Suites",
        fontsize=13.0,
        fontweight="bold",
        y=0.975,
        color=INK,
    )

    # ------------------------------------------------------------------
    # Top-left: Scaling Ladder (Rungs 1-4)
    # ------------------------------------------------------------------
    p1 = FancyBboxPatch(
        (0.015, 0.34), 0.475, 0.62,
        boxstyle="round,pad=0.010,rounding_size=0.018",
        facecolor="#fbfcfd", edgecolor="#d0d7de", linewidth=1.2, zorder=1,
    )
    ax.add_patch(p1)
    ax.text(0.03, 0.942, "(a) Complexity Scaling Ladder (514 to 5,538 Parameters)",
            fontsize=10.8, fontweight="bold", color=INK, va="top")

    rungs = [
        (
            "Rung 1: logreg (514 params) | Neon med, s0-4",
            "256 TF-IDF -> 2 (W1, b1) | lr=1e-3, wd=0\nK_init=3, K_post=2 (~6.8k input tok/rd, convex under wd=0)",
            "#eef4fc", BLUE,
        ),
        (
            "Rung 2a/2b: mlp (4,146 params) | Claude high & Neon med",
            "256 TF-IDF -> 16 (ReLU) -> 2 | lr=3e-4, wd=0.01\nMain s0-4 (K=10 + K=2,3); Neon pilot s100-102 (no-tools vs numpy)",
            "#f3efff", PURPLE,
        ),
        (
            "Rung 3: deepmlp (4,418 params) | Neon med, s0-7",
            "256 TF-IDF -> 16 -> 16 (ReLU) -> 2 | lr=3e-4, wd=0.01\nIsolates depth (W1, b1, W2, b2, W3, b3) at near-fixed param count",
            "#eef4fc", BLUE,
        ),
        (
            "Rung 4: attn640 (5,538 params) | Neon med, s0-7",
            "640-word seq (L<=24) -> E+pos_emb (D=8) -> 1-Head Attn\n+ Residual -> Mean Pool -> ReLU(+b1) -> W2+b2 | lr=3e-4, wd=0",
            "#eefaf6", AQUA,
        ),
    ]
    ry = 0.785
    for idx, (ttl, bdy, fc, ec) in enumerate(rungs):
        _box(ax, 0.032, ry - idx * 0.140, 0.440, 0.110, ttl, bdy,
             fc=fc, ec=ec, lw=1.3, title_fs=8.8, body_fs=7.6, pad=0.010)
        if idx < len(rungs) - 1:
            _arrow(ax, 0.252, ry - idx * 0.140 - 0.004,
                   0.252, ry - (idx + 1) * 0.140 + 0.114,
                   color=SLATE, lw=1.2)

    # ------------------------------------------------------------------
    # Top-right: attn640 Negation-Circuit Probe
    # ------------------------------------------------------------------
    p2 = FancyBboxPatch(
        (0.510, 0.34), 0.475, 0.62,
        boxstyle="round,pad=0.010,rounding_size=0.018",
        facecolor="#fbfcfd", edgecolor="#d0d7de", linewidth=1.2, zorder=1,
    )
    ax.add_patch(p2)
    ax.text(0.525, 0.942, "(b) Surgical attn640 Negation-Circuit Probes ($0 CPU)",
            fontsize=10.8, fontweight="bold", color=INK, va="top")

    _box(
        ax, 0.528, 0.788, 0.439, 0.105,
        "Checkpoints & Evaluation Slices",
        "Checkpoints: N_G(theta0), T_2/T_3(theta0), N_G(T_2/T_3), T_2(N_G)\nSlices: dev_neg (n=200), test*_neg (n=371), + 48 Minimal Pairs (0 [UNK])",
        fc="#ffffff", ec=SLATE, lw=1.2, title_fs=8.8, body_fs=7.5, pad=0.010,
    )

    _box(
        ax, 0.528, 0.628, 0.209, 0.116,
        "Uniform 1/L Ablation",
        "Sets A_ij = 1/L (confound-free)\nKeeps W_V magnitude & residual;\nisolates selective token routing",
        fc="#eefaf6", ec=AQUA, lw=1.3, title_fs=8.5, body_fs=7.4, pad=0.010,
    )
    _box(
        ax, 0.758, 0.628, 0.209, 0.116,
        "pos_emb=0 & no_attn",
        "pos_emb=0 tests distance gating;\nuse_attn=False drops W_V branch\n(reduces to bag-of-words mean)",
        fc="#fff8eb", ec=YELLOW, lw=1.3, title_fs=8.5, body_fs=7.4, pad=0.010,
    )

    _box(
        ax, 0.528, 0.478, 0.209, 0.108,
        "Attention-Mass Forensics",
        "Measures neg->sent vs sent->neg\nmass on dev_neg & minimal pairs\n(adj. vs 5+ token distance)",
        fc="#eef4fc", ec=BLUE, lw=1.2, title_fs=8.5, body_fs=7.4, pad=0.010,
    )
    _box(
        ax, 0.758, 0.478, 0.209, 0.108,
        "L2 vs. L2-SP Controls",
        "Tracks AlignedDelta vs DirFlip,\n|z_unneg|, Zero-L2 (lam 0.1..5),\n& Circuit-Only L2-SP",
        fc="#f3efff", ec=PURPLE, lw=1.2, title_fs=8.5, body_fs=7.4, pad=0.010,
    )

    _box(
        ax, 0.528, 0.356, 0.439, 0.086,
        "Key Confound Controlled Explicitly",
        "attn640 changes BOTH architecture and vocab (256 TF-IDF -> 640 tokens).\nNormal minus Uniform 1/L isolates attention routing within 640-vocab.",
        fc="#fff3ed", ec=ORANGE, lw=1.2, title_fs=8.5, body_fs=7.4, pad=0.010,
    )

    _arrow(ax, 0.632, 0.782, 0.632, 0.750, color=AQUA, lw=1.3)
    _arrow(ax, 0.862, 0.782, 0.862, 0.750, color=YELLOW, lw=1.3)
    _arrow(ax, 0.632, 0.622, 0.632, 0.592, color=BLUE, lw=1.3)
    _arrow(ax, 0.862, 0.622, 0.862, 0.592, color=PURPLE, lw=1.3)

    # ------------------------------------------------------------------
    # Bottom container: Three Zero-Dollar CPU Suites
    # ------------------------------------------------------------------
    p3 = FancyBboxPatch(
        (0.015, 0.025), 0.970, 0.278,
        boxstyle="round,pad=0.010,rounding_size=0.018",
        facecolor="#fbfcfd", edgecolor="#d0d7de", linewidth=1.2, zorder=1,
    )
    ax.add_patch(p3)
    ax.text(0.03, 0.288, "(c) Zero-Dollar CPU Verification & Mechanism Suites (Saved Checkpoints Only)",
            fontsize=10.8, fontweight="bold", color=INK, va="top")

    bw = 0.298
    by = 0.044
    bh = 0.208
    _box(
        ax, 0.030, by, bw, bh,
        "1. Statistical & Permutation Controls",
        "50-Seed Pool: random seeds 1000..1049 per arch\n"
        "Best-of-M (M in {5,10,50}) by fb CE & dev CE\n"
        "Perm -> Num: 5 random feature permutations\n"
        "of T_K(theta0) (all norms & [UNK] kept fixed)\n"
        "-> Separates init luck & norm scale vs semantics",
        fc="#ffffff", ec=RED, lw=1.3, title_fs=8.8, body_fs=7.6, pad=0.010,
    )
    _box(
        ax, 0.351, by, bw, bh,
        "2. Low-Data Sample-Efficiency Curve",
        "Nested stratified pools: N in {128, 256,\n"
        "512, 1,024, 2,048} (N=128 is the feedback set)\n"
        "Evaluates Num only vs LLM -> Num across\n"
        "fixed G=1,000 and early-stop dev CE step g*\n"
        "-> Tests label efficiency across all 4 rungs",
        fc="#ffffff", ec=BLUE, lw=1.3, title_fs=8.8, body_fs=7.6, pad=0.010,
    )
    _box(
        ax, 0.672, by, bw, bh,
        "3. Optimizer Geometry Suite",
        "Hyperparameters tuned strictly on pilot dev\n"
        "AdamW vs SGD+Mom(0.9), Muon (W1 vs W1+W2),\n"
        "MeZO (0-backprop SPSA, G_fwd=1k/5k), L2-SP\n"
        "(Plain & Split, anchored to T_K) on main mlp,\n"
        "low-data pools, logreg G=4k, & attn640 L2",
        fc="#ffffff", ec=AQUA, lw=1.3, title_fs=8.8, body_fs=7.6, pad=0.010,
    )

    out = FIGDIR / "fig_scaling_and_probes.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def generate_all_diagrams() -> list[Path]:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    return [plot_pipeline_orders(), plot_scaling_and_probes()]


if __name__ == "__main__":
    for p in generate_all_diagrams():
        print(p)
