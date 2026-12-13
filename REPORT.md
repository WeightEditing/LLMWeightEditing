# Results: Combining LLM Weight Editing with Gradient Training (SST-2, 256→16→2 MLP)

**Editor:** Claude Opus 5.5 (`claude-opus-5-5`), effort `high`, no tools (proposal: "GPT-6 Astra";
changed at the user's request; disabling tools was our interpretation of the proposal's
*recorded* tool-configuration requirement alongside its ban on gradients, optimizer calls, and
extra evaluations). **Main study:** 5 paired seeds (0–4), K = 10 editing rounds,
G = 1,000 AdamW steps (lr 3e-4, wd 0.01, batch 64). The protocol was frozen after a dev-only pilot
(seeds 100–102, K = 5) and before any test access (`protocol.json`, commit `40e7a2f`).
Test = SST binary test set (1,821 sentences). With 5 seeds the smallest possible two-sided
sign-flip p is 0.0625. All inference is **exploratory**, as the proposal specifies.

## Headline

| Condition | Test accuracy (mean ± SD) | Macro-F1 | Test CE |
|---|---|---|---|
| Numerical only N_G(θ0) | 0.6523 ± 0.0019 | 0.6510 | 0.6056 |
| LLM only T_K(θ0) | 0.6261 ± 0.0137 | 0.6214 | 0.6265 |
| Numerical → LLM T_K(N_G(θ0)) | 0.6521 ± 0.0046 | 0.6501 | 0.6075 |
| **LLM → numerical N_G(T_K(θ0))** | **0.6624 ± 0.0032** | **0.6612** | **0.5929** |
| Numerical → random sparse perturbation (control) | 0.6506 ± 0.0080 | 0.6484 | 0.6208 |
| Numerical → continued AdamW, wall-clock matched (≤ 50k steps) | 0.6266 ± 0.0074 | 0.6266 | 1.3332 |

**LLM-first gives a large early-learning head start and a small, consistent final advantage (+1.0 point).**
Starting AdamW from the LLM-written weights puts dev accuracy at 0.650 by step 100 (against
0.528 from random initialization), and the LLM → numerical path remains higher at G = 1,000:
the paired ordering difference Δ_s = A(T_K(N_G(θ0))) − A(N_G(T_K(θ0))) is **−0.0103** on test
(95% t-CI [−0.0137, −0.0070]), **negative in 5/5 seeds** (−0.013, −0.008, −0.008, −0.014,
−0.009; sign-flip p = 0.0625). On dev it is −0.0087 (4/5 negative). The final ~1-point gap is
small relative to editor variance, though consistent in sign across all five seeds.

![accuracy by condition](figures/main_accuracy_by_condition.png)
![ordering difference](figures/main_delta.png)

## Hypotheses

**H1 (useful initialization): supported.** LLM → numerical beats numerical only on test by
**+1.0 point in 5/5 seeds** (+0.0101, CI [+0.0056, +0.0146]; dev +0.0087, 4/5). The early-learning
advantage is large. At lr 3e-4, AdamW from θ0 sits on the majority class for about 100 steps,
while from T_K(θ0) it starts at the editor's level:

| AdamW step | 0 | 50 | 100 | 200 | 300 | 400 | 1000 |
|---|---|---|---|---|---|---|---|
| dev acc, from θ0 | 0.502 | 0.505 | 0.528 | 0.574 | 0.619 | 0.655 | 0.668 |
| dev acc, from T_K(θ0) | 0.633 | 0.652 | 0.650 | 0.656 | 0.662 | 0.668 | 0.677 |

The curves meet around step 400, but the LLM-initialized run still ends slightly higher. Gradient
training *refines* the written classifier rather than erasing it: 85% of the test examples T_K(θ0)
gets right are still right after training, against 81% for a random-start run on those same
examples.

![learning curves](figures/main_learning_curves.png)

**H2 (targeted repair): the repair happens but does not generalize.** Editing an already-trained
classifier fixes the errors it is shown: on the 128-sentence feedback set it corrected 44 examples
and broke only 6 (net +38 over 5 seeds; feedback accuracy 0.716 → 0.775). On test it corrected
**227** and introduced **229** errors (net −2; Δ vs numerical only = −0.0002, CI ±0.0066).
Test accuracy is flat across all 10 rounds (0.652 → 0.656 → 0.652). The edits are
indistinguishable from the forward-only random sparse-perturbation control
(+0.0014, CI [−0.011, +0.014]). The editor's own summaries show why: after training, the
remaining feedback errors are mostly idiosyncratic, and the edits push weakly-sentimental tokens
("study", "year", "'ve seen", "comedy") toward the classes of a few feedback sentences. That fits
the 128-sentence sample rather than sentiment. The proposal's "may introduce errors elsewhere"
is exactly what happens: collateral errors cancel the gains one-for-one.

**H3 (compatibility depends on update size): supported. It is a preservation vs. adaptation trade-off.**

| AdamW after T_K(θ0) at | test acc (LLM start) | test acc (random start) | LLM-correct examples retained | prediction agreement with T_K(θ0) | relative param change |
|---|---|---|---|---|---|
| 1 × lr | 0.6624 | 0.6523 | 0.854 | 0.780 | 0.331 |
| 0.1 × lr | 0.6415 | 0.5202 | 0.946 | 0.917 | 0.031 |
| 0.01 × lr | 0.6292 | 0.4996 | 0.980 | 0.973 | 0.003 |

Smaller learning rates preserve more of the written behaviour (98% retained at 0.01×), at the cost
of slower adaptation. Only the full learning rate lets training add the ≈3.6 points the editor
cannot reach. At every rate the LLM start beats the matching random start (+1.0, +12.1, +13.0
points, 5/5 seeds each).

## Other findings

- **LLM only** reaches 0.626 test accuracy with no gradients, against 0.652 for AdamW and 0.499
  for θ0. Almost all of this comes in rounds 1–3 (test 0.499 → 0.574 → 0.604 → 0.632). From
  there it plateaus and drifts slightly down (0.626 at round 10) while feedback CE keeps falling,
  which is overfitting the feedback set. Every trajectory builds the same kind of solution: two
  hidden units rewritten as positive- and negative-lexicon detectors wired to the output.
  Later rounds are small reweightings of individual words.
- **Failure mode: out-of-vocabulary feature names.** In 2/10 LLM-only trajectories the first patch
  was invalid: it named sentiment words ("wonderful", "portrait") that are not among the 256
  features. After seeing the error, the editor switched to integer indices and succeeded. Overall,
  over 100 rounds: 94 accepted, 4 rejected, 2 invalid.
- **More conventional training is worse, not better.** Continuing AdamW for the editor's wall-clock
  time (about 3 min ≈ millions of steps, capped at 50k) overfits badly (feedback 0.91, test 0.627,
  test CE 1.33). Within the same wall time, editing (0.652) beats extra AdamW. That says more about
  G = 1,000 already being at the dev optimum than about editing.
- **Random perturbation from θ0** (same K and acceptance rule, no LLM) stays at chance (0.507).
  The LLM-only gain is therefore not an artifact of the accept-if-better loop.

![editing rounds](figures/main_editing_rounds.png)

## Cost (per seed, per trajectory, means)

| | LLM-only trajectory | Num→LLM trajectory | AdamW N_G |
|---|---|---|---|
| Editor input / output tokens | 240k / 18.8k (10.6k thinking) | 239k / 18.8k (11.6k thinking) | – |
| Editor cost | $2.30 | $2.29 | – |
| Wall time | 181 s | 181 s | ≈ 0.07 s (CPU) |
| Target forward examples | 2,560 | 2,560 | 64,000 |
| Backward steps | 0 | 0 | 1,000 |

Whole study: $22.93 (main) + $7.0 (pilot) + $0.27 (smoke test). Equal hybrid budgets isolate the
effect of order. They do **not** make editing cost-equivalent to numerical training: an editing
round costs about 2,500× the wall time of the entire AdamW run.

## Caveats

- 5 seeds, one task, one 4,146-parameter model, one editor. The Δ and H1 effects are about one
  point of accuracy. They are consistent in sign across seeds (5/5), but the CIs are seed-level
  only and do not cover editor sampling variance across repeated trajectories from the same θ0.
- The bag-of-words ceiling is low (about 0.67 dev, and 7–9% of sentences have no active feature),
  which limits what any method can do.
- Editor outputs are not deterministic, so re-running calls the model again. The saved prompts,
  responses and patches (`results/main/seed*/`) are the record of what was run.
- The advantages likely reflect the editor's pretrained lexical knowledge of sentiment
  (it writes lexicon units). They do not show general optimizer superiority or scalability.
- Not run (optional in the proposal): masked feature names, the 256-sentence training condition.

Full tables (dev, feedback, all paired differences, per-seed values): `results/main/tables.md`.
Pilot tables: `results/pilot/tables.md`. Raw numbers: `results/main/summary_with_test.json`.
Process and deviations: `LAB_NOTEBOOK.md`.

## Extension: giving the editor a tool (exploratory, not in the frozen protocol)

Same pilot seeds (100–102), same θ0 and N_G(θ0), K = 5, same prompt plus one "Tool" section.
(A) **Calculator** (`calc`): one arithmetic expression per call, no variables, no data.
(B) **Calculator + `dot()`** (`calcdot`): same as `calc`, adding `dot(a, b)` for two equal-length lists.
(C) **numpy + math** (`numpy`): isolated Python process with only numpy/math importable, preloaded with the
current weights and the ≤16 misclassified feedback examples already shown in the prompt. Gradient
descent, fitting and automated search over candidate patches were prohibited in the prompt; all
calls were logged and audited. All variants: at most 30 calls per round. The harness still evaluates
exactly one candidate per round on the full feedback set. Implementation: `src/tool_server.py`
(MCP stdio server), `scripts/run_editing.py pilot --tools calc|calcdot|numpy`, `scripts/analyze_tools.py`.

| Editor | LLM only (dev) | Num → LLM (dev) | LLM → Num (dev) | LLM → Num (test) |
|---|---|---|---|---|
| No tools (pilot) | 0.633 | 0.673 | 0.673 | 0.666 |
| Calculator | 0.650 | 0.675 | 0.680 | 0.667 |
| Calculator + dot() | 0.641 | 0.680 | 0.683 | 0.664 |
| numpy + math | 0.648 | 0.672 | **0.692** | **0.673** |

Numerical only: dev 0.672, test 0.650. Mean of 3 seeds.

- **The gain shows up mostly in LLM → numerical.** The numpy editor's starting point beats the
  no-tools one at every AdamW step (dev at step 100: 0.670 against 0.639). It ends higher too:
  +1.9 dev and +0.7 test. With the calculator variants the gains are smaller (+0.7 to +1.0 dev, within ±0.2 test).
- **Num → LLM is unchanged.** On test, corrected and introduced errors largely cancel (numpy:
  +81/−75; no tools: +88/−90; calcdot made larger edits at +188/−154, net +34, on 3 seeds), so the tools do not fix the overfitting to the feedback set.
- **The tools were used sparingly:** 1.1 calls per round for `calc`, 0.8 for `calcdot` (20/23 calls used `dot()` with 0 errors, vs 28% syntax errors in `calc`), and 2.4 for `numpy`,
  against a cap of 30. Reading the logs: in every numpy round the editor built its intended
  patch in the sandbox and compared the cross-entropy on the shown examples before and after. In
  10 of 30 rounds it tried 2–3 variants (usually rescaling the edit) before submitting. The words
  to edit were chosen semantically, for example hand-written positive and negative word lists;
  the sandbox was used to check the effect and tune the size. That is a small, manual private
  evaluation on the shown errors, not automated search. Costs were $8.90 (`calc`), $7.73 (`calcdot`), and $8.72 (`numpy`), against $7.03 without tools. Rounds took 193 s (`calc`), 27 s (`calcdot`), and 152 s (`numpy`), against 21 s without tools.
- **Audit:** 3 numpy calls were flagged automatically. On reading, all were per-feature polarity
  scans (`for j in range(256)`), not search or fitting. No violations were found.
- **Caveat:** these are 3 seeds, and the differences (≤ 2 points) are about the size of the
  variation between seeds and between editor samples. Treat them as a hint, not a result.
Full tables: `results/ext_tools/tables.md`.

## Extension: attention + larger vocabulary, step 1 (training only, dev only)

Pilot training run (`src/attn_model.py`, `scripts/pilot_attn.py`, `results/ext_attention/`, seeds 100–102, 4,000 AdamW steps over `lr ∈ {3e-4, 1e-3, 3e-3}` × `wd ∈ {0, 0.01}`) testing whether a 1-head, 1-layer residual attention architecture and a larger vocabulary help on the 2,048-sentence pool before adding an editor:

| Setup | Params | Pool `[UNK]` share | Best dev accuracy | Negation-dev (n=200) at step 4,000 |
|---|---|---|---|---|
| Bag-of-words MLP | 4,146 | — | 0.672 | 0.623 |
| 248 words / D=16, attention | 5,186 | 67% | 0.670 | 0.608–0.615 |
| 248 words / D=16, no attention | 4,418 | 67% | 0.674 | 0.608–0.623 |
| 640 words / D=8, attention | 5,538 | 53% | 0.694 | 0.598–0.647 |
| 640 words / D=8, no attention | 5,346 | 53% | 0.695 | 0.598–0.640 |

- Expanding the vocabulary to 640 unigrams raises dev accuracy by ~2 points, but gradient training on 2,048 sentences learns no useful attention (matching the no-attention residual baseline and overfitting earlier) and leaves negation sentences at 0.60–0.65.

## Extension: trajectory alignment, lexicon survival, four-axis budgets & McNemar test (exploratory)

Computed at $0 on the saved `results/main/` checkpoints (`scripts/analyze_trajectories.py` → `results/ext_trajectories/tables.md`), with deterministic AdamW replay verified to `max abs diff = 0.00e+00` across all 5 seeds:

- **Update direction alignment:** Accepted LLM updates align weakly with $-\nabla\mathcal{L}_{\text{fb}}(\theta_{k-1})$ (mean cosine `0.078 ± 0.048` full / `0.171 ± 0.101` on `W1` for `LLM only`; `0.099 ± 0.051` full / `0.116 ± 0.061` on `W1` for `Num → LLM`), and are near zero or negative against $-\nabla\mathcal{L}_{\text{pool}}$ (`0.004 ± 0.035` / `-0.028 ± 0.051`) and $-\nabla\mathcal{L}_{\text{dev}}$ (`-0.005 ± 0.030` / `0.008 ± 0.041`). In `LLM only` rounds 5–10, alignment with $-\nabla\mathcal{L}_{\text{dev}}$ turns negative (down to `-0.031` full / `-0.102` on `W1` at round 6) while feedback alignment stays positive—directly reflecting feedback overfitting. Cumulatively from $\theta_0$, `cos(T_K(θ0)−θ0, N_G(θ0)−θ0)` is only `0.080 ± 0.079`.
- **Magnitude, sparsity & effective rank:** `LLM only` moves far in sparse, low-rank steps (`‖Δθ‖₂ = 14.33 ± 2.86`, `12.7%` of parameters changed, effective rank of $\Delta W_1$ = `1.96 ± 0.04`), whereas `Num only` updates `100%` of parameters (`‖Δθ‖₂ = 5.38 ± 0.13`, rank `1.48 ± 0.04`).
- **Lexicon-unit survival (`LLM → Num`):** The editor inflates two hidden units from norm `0.575` to `9.969 ± 2.041` while leaving the other 14 at `0.575 ± 0.003`. Subsequent AdamW keeps those top-2 units nearly intact (`W1` cosine `0.9960 ± 0.0018`, norm ratio `1.005 ± 0.007`, `W2` cosine `0.9992 ± 0.0013`) while adapting the remaining 14 units (`W1` cosine `0.4492 ± 0.0226`, norm growing `2.201×` to `1.266 ± 0.117`).
- **Iso-round, iso-cost & early-stopped wall-clock controls:** At matched `K = 2` and `K = 3` (about `$0.50–$1.00`), `LLM → Num` reaches `0.6684` and `0.6677` test accuracy (`Δ_s = −0.0130` and `−0.0131`), slightly outperforming `K = 10` (`0.6624`). Within the 181 s editing wall-clock budget (≤50k steps), dev-CE early-stopped AdamW selects step ~1,080 (`0.08 s` from $\theta_0$) and reaches `0.6516 ± 0.0032` test accuracy (or `0.6514 ± 0.0015` continuing from `N_G(θ0)`), confirming that `G = 1,000` is already at the numerical optimum and that early-stopped pure AdamW does not close the ~1-point gap to `LLM → Num` (whereas unstopped 50k AdamW overfits to `0.6266`).
- **Paired McNemar test (`LLM → Num` vs `Num only` on 1,821 test sentences):** Per-seed discordant counts `(b = Num✓ & LLM→Num✗, c = Num✗ & LLM→Num✓)` favor `LLM → Num` in 5/5 seeds: `(49, 72)` `p=0.045`, `(62, 81)` `p=0.132`, `(72, 89)` `p=0.207`, `(57, 65)` `p=0.526`, `(64, 89)` `p=0.052`; pooled across the 5 seeds `b = 304, c = 396` (net `+92`, exact binomial `p = 5.73e-4`, continuity-corrected χ² `p = 5.83e-4`, noting the 5 seeds share the same 1,821 sentences). At the unique-sentence level (seed-mean accuracy), `LLM → Num` beats `Num only` on `156` sentences vs `127` worse (`1,538` tied; sign-test `p = 0.096`).

Full tables and figures: `results/ext_trajectories/tables.md`, `results/ext_trajectories/traj_alignment.png`, `results/ext_trajectories/traj_norms_rank_survival.png`, `results/ext_trajectories/budget_four_axes.png`, `results/ext_trajectories/mcnemar_test.png`.
