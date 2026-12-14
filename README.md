# LLMWeightEditing: Combining LLM Weight Editing with Gradient Training

In this repository, we test whether direct LLM weight editing improves gradient training on sentiment classification. Across four architectures from 514 to 5,538 parameters, AdamW initialized from LLM-written weights boosts step-100 accuracy by 6.0 to 19.1 percentage points, raises final accuracy, cuts label needs by 8x to 16x, and inserts causal negation-routing attention circuits that AdamW fails to learn from scratch. Edits applied after gradient training fail to generalize on every architecture, exposing a sharp write- vs. read-interpretability gap.

---

## Hypotheses and Methodology

We evaluate binary SST-2 sentiment classification (root labels 0/1 negative, 3/4 positive, neutral 2 dropped) on fixed splits: a 2,048-sentence training pool, a 128-sentence internal feedback subset (the only labeled training data shown to the editor), an 872-sentence dev split, and a 1,821-sentence test split (frozen `test` in main, exploratory `test*` in extensions).

We test three hypotheses about pairing LLM edits with gradient updates:

* **H1 (Initialization):** `LLM -> Num` speeds up early learning and raises final accuracy by supplying a useful semantic starting point.
* **H2 (Post-training repair):** `Num -> LLM` fixes residual post-training errors, even if those edits introduce collateral mistakes.
* **H3 (Preservation vs. adaptation):** Smaller post-edit learning rates preserve more of the written classifier while slowing adaptation to the full training pool.



Every seed $\theta_0$ runs four paired conditions under matched editing ($K$) and gradient ($G = 1,000$ AdamW steps, batch size 64) budgets: `Num only` ($N_G(\theta_0)$), `LLM only` ($T_K(\theta_0)$), `LLM -> Num` ($N_G(T_K(\theta_0))$), and `Num -> LLM` ($T_K(N_G(\theta_0))$). In `src/editor.py`, each stateless round gives the editor the architecture layout, weights to three decimal places, feedback cross-entropy (CE) and accuracy, up to 16 worst feedback errors, and a one-line history, with no files or shell. Patches (`set`, `add`, `scale`, or batch token-row edits on `E` in `attn640`) are kept only when feedback CE strictly drops. We measure order effects via the paired per-seed gap $\Delta_s = A(T_K(N_G(\theta_0))) - A(N_G(T_K(\theta_0)))$ at strictly matched $K$ (negative $\Delta_s$ means `LLM -> Num` wins), and `scripts/verify_gemini_runs.py` replayed all 135 post-freeze Gemini rounds to `0.00e+00` parameter and CE error.

---

## Key Rigorous Results

### 1. H1 Confirmed: Early Acceleration, Final Gains, and Scaling

In the frozen 5-seed main study (`mlp`, 4,146 params, Claude Opus 5.5, $K = 10$), `LLM -> Num` reaches 0.650 dev accuracy by step 100 (vs. 0.528 from $\theta_0$) and wins by +1.01 pp on frozen test (0.6624 ± 0.0032 vs. 0.6523 ± 0.0019, 95% CI [+0.56, +1.46] pp, 5/5 seeds, minimum exact sign-flip $p = 0.0625$, pooled McNemar $b = 304$ vs. $c = 396$, $p = 5.73 \times 10^{-4}$). Standalone progress peaks in rounds 1 to 3 before feedback overfitting sets in, so matched $K = 2$ lifts frozen test to 0.6684 ($\Delta_s = -0.0130$).

Gains hold across all four scaling rungs at strictly matched $K = 2$ (`test` is frozen and `test*` is exploratory):

| Rung and Arch (Params) | Editor (Seeds) | Step-100 Dev (`Num` to `L->N`) | `Num only` (dev / test) | `LLM -> Num` (dev / test) | `Num -> LLM` (dev / test) | $\Delta_s$ (dev / test) | Init USD |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **R1: `logreg**` (514) | Neon med (s0-4) | 0.620 to **0.680** (+6.0 pp) | 0.6743 / 0.6558* | **0.6924** / **0.6704*** | 0.6718 / 0.6555* | -0.0206 / -0.0149* | $0.37 |
| **R2a: `mlp**` (4,146) | Claude high (s0-4) | 0.528 to **0.639** (+11.2 pp) | 0.6679 / 0.6523 | **0.6819** / **0.6684** | 0.6644 / 0.6555 | -0.0174 / -0.0130 | $0.50 |
| **R2b: `mlp**` (4,146) | Neon med (s100-102) | 0.491 to **0.677** (+18.6 pp) | 0.6716 / 0.6498* | **0.6896** / **0.6681*** | 0.6720 / 0.6515* | -0.0176 / -0.0167* | $0.62 |
| **R3: `deepmlp**` (4,418) | Neon med (s0-7) | 0.513 to **0.670** (+15.8 pp) | 0.6703 / 0.6498* | **0.6897** / **0.6728*** | 0.6717 / 0.6518* | **-0.0179** / **-0.0209*** | $0.65 |
| **R4: `attn640**` (5,538) | Neon med (s0-7) | 0.508 to **0.699** (+19.1 pp) | 0.6802 / 0.6763* | **0.7129** / **0.6977*** | 0.6921 / 0.6831* | **-0.0208** / -0.0146* | $0.83

 |

At $K = 3$ (init-only), `attn640` reaches 0.7189 ± 0.0114 dev (+3.87 pp over `Num only`, 8/8 seeds, $p = 0.00781$) and 0.7011 `test*` ($p = 0.02344$), `deepmlp` reaches 0.6881 ± 0.0130 dev (+1.78 pp, 7/8 seeds, $p = 0.03125$) and 0.6713 `test*` (8/8 seeds, $p = 0.00781$), and pooled McNemar tests on `test*` favor `LLM -> Num` on `logreg` ($p = 2.31 \times 10^{-3}$), `deepmlp` ($p = 1.06 \times 10^{-10}$, unique-sentence $p = 0.0034$), and `attn640` ($p = 2.27 \times 10^{-10}$, unique-sentence $p = 0.0489$).

### 2. Ruled-Out Controls and Low-Data Efficiency

Zero-dollar CPU verification suites rule out lucky seeds, parameter scaling, and short training budgets:

* **50-seed and Best-of-50 baselines:** Across all rungs, `LLM -> Num` lands at the 100th percentile (+1.68 to +4.76 SD) of 50 random `Num only` seeds on dev (98th to 100th on test/`test*`), beating Best-of-50 restarts under feedback-CE and oracle dev-CE selection.
* **Feature-permutation control (`Perm -> Num`):** A random permutation of vocabulary columns in $T_K(\theta_0)$ keeps norms fixed while breaking word meaning. On Claude `mlp`, this isolates a +2.03 pp ($K = 2$) and +1.85 pp ($K = 10$) semantic gain on dev (+2.72 and +2.55 pp frozen test, 5/5 seeds), while Neon's large norms ($\vert{}\vert{}\Delta\theta\vert{}\vert{}_2$ up to 48.2) turn permuted weights into an anti-prior 6.2 to 11.8 pp below `Num only`.
* **Wall-clock and sparse-perturbation controls:** Pure AdamW over the editor's 181-second budget hits 50,000 steps and overfits (0.6266 test, 1.333 test CE). Early stopping by dev CE within that budget peaks at step 1,080 (0.6516 test), leaving the 1.0 pp gap intact, and random sparse perturbation from $\theta_0$ stays at chance (0.5065 test).
* **Low-data efficiency (8x to 16x fewer labels):** Under dev-CE early stopping on nested pools ($N = 128$ to 2,048), Neon `LLM -> Num` ($K = 2$) trained on 128 labels beats 2,048-label `Num only` on every architecture (0.6816 to 0.6978 vs. 0.6703 to 0.6802 dev), and 256 labels still beat 2,048 at fixed $G = 1,000$ on `logreg`, `mlp`, `deepmlp`, and `attn640`.

### 3. H2 Refuted: Feedback Overfitting and Read-Interpretability Asymmetry

Edits applied after training fail to generalize beyond the 128 feedback sentences across every rung (-0.25 to +1.19 pp dev vs. `Num only`). In main `mlp`, `Num -> LLM` fixes 44 feedback errors while adding 6 (0.7156 to 0.7750), yet on frozen test it fixes 227 and adds 229 (net -2, diff -0.0002, CI [-0.0068, +0.0064]), matching random sparse perturbation (0.6506). On `attn640`, Gemini zeros ~5,530 of 5,538 weights from $\theta_0$ to write modular attention circuits, whereas from $N_G(\theta_0)$ it changes zero parameters in `W_Q`, `W_K`, `W_V`, or `b1` across all 16 rounds (touching `pos_emb` in 1/8 seeds), instead rescaling `W2`/`b2` (1.20x to 2.40x) and nudging ~716 entries of `E`.

### 4. Causal Negation Circuits in `attn640`

Standard gradient training on 2,048 sentences fails to learn useful attention in `attn640` even after 4,000 steps, matching a no-attention baseline (0.694 vs. 0.695 dev). Zero-dollar probes (`scripts/ext_attn_circuit_probe.py`) confirm that Gemini's negation circuit is causal and survives AdamW:

* **Attention mass survives:** On `dev_neg` ($n = 200$), `T2` and `T3` place 0.332 and 0.355 mass on `neg -> sent` (2.4–2.6x uniform 0.136), rising to 0.359 and 0.379 post-AdamW (vs. 0.124 `Num only`), with strong locality on 48 minimal pairs (0.693 to 0.735 adjacent vs. 0.410 to 0.445 at 5+ tokens).
* **Confound-free ablations:** Uniform $1/L$ ablation drops `dev_neg` by +3.06 / +3.81 pp ($K = 2/3$) and `test*_neg` ($n = 371$) by +0.77 / +1.95 pp (vs. +0.56 / -0.13 pp `Num only`). Full attention removal drops dev below the bag-of-words ceiling (0.6654 / 0.6469), and `pos_emb = 0` drops `test*_neg` by +1.65 pp at $K = 3$ post-AdamW.
* **Margin inflation and L2-SP:** Minimal-pair `DirFlip` falls post-AdamW (0.237 to 0.052 at $K = 2$) despite intact `AlignedDelta` (+1.60 vs. +1.59 pre-AdamW, +0.26 `Num only`), because AdamW doubles base margins `|z_unneg|` (2.20 to 3.98). An L2-SP anchor toward $T_K(\theta_0)$ ($\lambda = 5, wd = 0$) fixes Seed-3 norm blowup (`||W2||_2 = 27.41`), cuts `|z_unneg|` to 3.34, raises `DirFlip` to 0.078 ($K=2$) / 0.112 ($K=3$), holds `attn640` $K = 2$ at 0.7132 dev, and lifts `test*_neg` from 0.6813 to 0.6867.



### 5. H3 and Optimizer Geometry

H3 holds as a clear preservation-adaptation trade-off, and optimizer preconditioning governs whether the LLM prior survives:

* **Learning-rate trade-off (H3):** AdamW from $T_{10}(\theta_0)$ at 1x, 0.1x, and 0.01x LR scores 0.6624, 0.6415, and 0.6292 on test while retaining 85.4%, 94.6%, and 98.0% of LLM-correct predictions, beating random-start AdamW at all three rates (+1.0 to +13.0 pp).
* **AdamW vs. SGD + Momentum:** LLM edits sit nearly orthogonal to gradients ($\cos = 0.080$), inflating 2 hidden units to norm 9.97 while leaving 14 at 0.575. AdamW's per-coordinate $1/\sqrt{v}$ scaling preserves those top-2 units (cosine 0.996, norm ratio 1.005), whereas plain SGD + Momentum erases the gain (0.6433 vs. 0.6624 test) by shrinking them to 0.210.
* **Muon, MeZO, and L2-SP:** Muon on `W1` alone edges AdamW (0.6821 dev, 0.6664 test), while orthogonalizing `W2` hurts. Backprop-free `LLM -> MeZO` beats random-start MeZO by +14.1 pp dev (0.6507 vs. 0.5094). On `logreg` ($wd = 0, G = 4,000$), L2-SP holds `LLM -> Num` at 0.6901 dev while `Num only` AdamW overfits to 0.6608.



### 6. Tools and Cross-Editor Budgets

Pilot runs on `mlp` (seeds 100 to 102) show that arithmetic is rarely the bottleneck and extra tool calls can amplify feedback overfitting. `calc` and `calcdot` leave accuracy nearly flat, while `numpy` boosts Claude at $K = 2$ (0.6957 dev, 0.6766 `test*`, $0.67/seed) yet makes Neon hit its 8-call cap in 11/15 rounds, doubling cost ($1.82 vs. $0.92 at $K = 3$) and lowering dev accuracy (0.675 to 0.685 vs. 0.690 to 0.694 no-tools). At $K = 3$ without tools, Neon `LLM only` reaches 0.6728 dev, matching `Num only` (0.6716) with zero gradients while spending 4.5x to 6.4x more output tokens than Claude.

---

## Repository Map

Core code, reports, and saved artifacts live in four locations:

* `REPORT.md`, `REPORT.pdf`, and `LAB_NOTEBOOK.md`: Full consolidated report and chronological log.
* `src/`: Stateless editor (`editor.py`), MCP tool server (`tool_server.py`), and attention model (`attn_model.py`).
* `scripts/`: Deterministic replay, negation-circuit probes, and micro-check suites.
* `results/`: Per-seed checkpoints, tables, and digests across all main, scaling, control, and optimizer runs.



---

## Most Promising Next Experiments

Our current data proves that LLM-written initializations work mechanistically up to 5,538 parameters, yet several causal confounds, practical baselines, and scaling walls remain open. We should prioritize these eight experiments next:

* **Standard L2 vs. L2-SP on `attn640` ($0 CPU):** Because `attn640` ran at `wd = 0`, L2-SP mixes margin regularization with anchoring to $T_K(\theta_0)$. Zero-centered L2 and selective circuit-only L2-SP (`W_Q`, `W_K`, `W_V`, `pos_emb`) will separate both effects.
* **Within-seed editor variance (Option D):** Every `(seed, condition)` ran once, so spreads mix seed and editor variance. Five repeated trajectories from one $\theta_0$ will verify whether 1 to 2 pp gaps ($K = 2$ vs. $K = 3$, tools, `mlp` L2-SP) are real.
* **Opaque feature names:** A control that replaces English words with opaque IDs (`tok_001` to `tok_640`) will separate pretrained lexical knowledge from pure in-context optimization and test whether editors still synthesize local attention from errors alone.
* **Iso-dollar LLM-prior baselines:** A fair practical benchmark should spend the exact same $0.37 to $0.86 API budget on zero-shot pseudo-labeling, soft-logit distillation, or synthetic negation pairs for `attn640` to pinpoint where weight writing beats data-space distillation.
* **Readable views and clean slots to rescue H2:** `Num -> LLM` failed because raw trained floats were unreadable. SVD-aligned hidden bases, head attribution summaries, or a held-out zero-initialized residual slot for patching will test whether read-interpretability scaffolds unlock post-training repair.
* **Programmatic weight generators and loop guards:** Raw tensor prompts hit 40,949 tokens per round at 5,538 parameters. Compact weight-generation code, low-rank $UV^\top$ patches, or LoRA initializations can scale to larger Transformers, while feedback batch rotation or validation gates can curb post-round-3 overfitting.
* **Non-lexical tasks and OOD stress tests:** Modular arithmetic (grokking Fourier circuits), physics control (CartPole), small graph tasks, and shifted sentiment domains (IMDb, Yelp, double negation, sarcasm) will test whether LLM-written circuits unlock algorithmic generalization and OOD robustness beyond lexical priors.
* **Preconditioning mechanism sweeps:** Wider sweeps over `SignSGD`, `RMSProp`, `Lion`, coupled vs. decoupled weight decay, and unit-wise differential learning rates across controlled scale ratios will isolate whether prior survival requires $1/\sqrt{v}$ scaling, bounded sign steps, or decoupled decay.
* **Additional seeds on `logreg` (R1) or `mlp` (R2b):** Rung 3 (`deepmlp`) and Rung 4 (`attn640`) now reach $n = 8$ seeds (`0–7`) and clear $p < 0.05$ on primary `dev` (`p = 0.03125` and `0.00781`) and `test*` (`p = 0.00781` and `0.02344`). By contrast, `logreg` remains at 5 seeds (hitting the $n = 5$ exact floor `p = 0.0625`), and Neon `mlp` (R2b) currently relies on 3 pilot seeds (`100–102`). A fourth initialization round ($K = 4$, init-only) remains optional on `attn640` (~$0.39/seed from saved `round03` checkpoints).