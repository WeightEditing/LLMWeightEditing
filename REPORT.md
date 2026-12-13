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

---

## Exploratory Extensions (Post-Frozen Study)

All experiments below were run outside the frozen `protocol.json` main study (`results/main/`, `mlp`, Claude Opus 5.5 `high`, seeds `0–4`, `K=10`). Throughout these exploratory sections, **dev (`n=872`) is primary**, `main` test (`n=1,821`) is the frozen-protocol test split, and **all non-main test evaluations are marked exploratory (`test*`, `n=1,821`)**. Spreads are `mean ± sample SD (ddof=1)` across seeds. All Gemini runs used `gemini-4-neon` (`thinkingLevel="medium"`, `105/105` rounds verified via deterministic prompt/patch/AdamW replay with `0.00e+00` diff in `scripts/verify_gemini_runs.py`, total spend `$36.9361`).

### (a) Option B: Complexity & Interpretability Scaling Ladder (Rungs 1–4)

We scaled the target architecture from 514 to 5,538 parameters across four rungs (`G=1,000`, `batch_size=64`), comparing `gemini-4-neon` (`medium`) on Rungs 1, 2b, 3, and 4 against `claude-opus-5-5` (`high`) on Rung 2a (`main`, sliced cleanly by round). Primary paired ordering gap $\Delta_s = A(T_K(N_G(\theta_0))) - A(N_G(T_K(\theta_0)))$ is computed at **strictly matched `K=2`**, with `round03` (`K=3`) reported separately.

| Rung & Architecture (`lr`, `wd`) | Editor (Seeds) | `K` | Step-100 Dev (`Num` → `LLM→Num`) | `Num only` (dev / test or test*) | `LLM only` (dev / test or test*) | `LLM→Num` (dev / test or test*) | `Num→LLM` (dev / test or test*) | `Δ_s` (dev / test or test*) | Init USD |
|---|---|---|---|---|---|---|---|---|---|
| **Rung 1: `logreg`** (`514p`, `1e-3, 0`) | Neon `med` (s0–4) | **2 (matched)** | 0.6200±0.0241 → **0.6798±0.0027** | 0.6743±0.0039 / 0.6558±0.0054* | **0.6794±0.0060** / **0.6629±0.0045*** | **0.6924±0.0067** / **0.6704±0.0071*** | 0.6718±0.0034 / 0.6555±0.0017* | **-0.0206±0.0062** / -0.0149±0.0081* | \$0.37±0.03 |
| *(round03)* | Neon `med` (s0–4) | **3 (init-only)** | → 0.6766±0.0016 | — | 0.6784±0.0045 / 0.6615±0.0050* | 0.6901±0.0080 / 0.6690±0.0071* | — | — | \$0.54±0.04 |
| **Rung 2a: `mlp`** (`4,146p`, `3e-4, 0.01`) | Claude `high` `main` (s0–4) | **2 (matched)** | 0.5278±0.0491 → 0.6394±0.0199 | 0.6679±0.0043 / 0.6523±0.0019 | 0.6096±0.0677 / 0.6042±0.0596 | **0.6819±0.0114** / **0.6684±0.0092** | 0.6644±0.0052 / 0.6555±0.0038 | -0.0174±0.0129 / -0.0130±0.0106 | \$0.50±0.04 |
| *(matched K=3)* | Claude `high` `main` (s0–4) | **3 (matched)** | → 0.6495±0.0194 | — | 0.6360±0.0153 / 0.6315±0.0170 | **0.6837±0.0106** / **0.6677±0.0071** | 0.6667±0.0064 / 0.6546±0.0035 | -0.0170±0.0101 / **-0.0131±0.0052** | \$0.73±0.05 |
| *(full K=10)* | Claude `high` `main` (s0–4) | **10 (matched)** | → 0.6500±0.0125 | — | 0.6326±0.0199 / 0.6261±0.0137 | 0.6766±0.0033 / 0.6624±0.0032 | 0.6679±0.0065 / 0.6521±0.0046 | -0.0087±0.0075 / -0.0103±0.0027 | \$2.30±0.06 |
| **Rung 2b: `mlp`** (`4,146p`, `3e-4, 0.01`) | Neon `med` `pilot` (s100–102) | **2 (matched)** | 0.4912±0.0007 → **0.6774±0.0067** | 0.6716±0.0024 / 0.6498±0.0008* | 0.6697±0.0080 / 0.6520±0.0113* | **0.6896±0.0107** / **0.6681±0.0078*** | 0.6720±0.0046 / 0.6515±0.0008* | -0.0176±0.0063 / -0.0167±0.0081* | \$0.62±0.03 |
| *(round03)* | Neon `med` `pilot` (s100–102) | **3 (init-only)** | → 0.6804±0.0065 | — | 0.6728±0.0053 / 0.6528±0.0070* | 0.6934±0.0161 / 0.6701±0.0071* | — | — | \$0.92±0.05 |
| **Rung 3: `deepmlp`** (`4,418p`, `3e-4, 0.01`) | Neon `med` (s0–4) | **2 (matched)** | 0.5161±0.0268 → **0.6700±0.0069** | 0.6722±0.0099 / 0.6511±0.0038* | 0.6656±0.0060 / 0.6613±0.0052* | **0.6846±0.0131** / **0.6718±0.0087*** | 0.6745±0.0093 / 0.6539±0.0068* | -0.0101±0.0191 / **-0.0179±0.0068*** | \$0.64±0.05 |
| *(round03)* | Neon `med` (s0–4) | **3 (init-only)** | → 0.6697±0.0068 | — | 0.6667±0.0070 / 0.6611±0.0057* | 0.6892±0.0150 / 0.6737±0.0073* | — | — | \$0.91±0.04 |
| **Rung 4: `attn640`** (`5,538p`, `3e-4, 0.0`) | Neon `med` (s0–4) | **2 (matched)** | 0.5025±0.0140 → **0.7000±0.0096** | 0.6814±0.0088 / 0.6756±0.0156* | 0.6892±0.0074 / 0.6741±0.0072* | **0.7087±0.0207** / **0.6926±0.0207*** | 0.6862±0.0136 / 0.6783±0.0176* | -0.0225±0.0196 / -0.0143±0.0317* | \$0.86±0.09 |
| *(round03)* | Neon `med` (s0–4) | **3 (init-only)** | → 0.6961±0.0067 | — | 0.6915±0.0068 / 0.6741±0.0090* | **0.7167±0.0128** / **0.6958±0.0156*** | — | — | \$1.20±0.09 |

- **Gains hold across all 4 rungs:** Across `514` to `5,538` parameters, `LLM→Num` delivers a `+6.0` to `+19.8` percentage-point step-100 early-learning jump and outperforms `Num only` at `G=1,000` (`+1.2` to `+3.5` dev pts, `+1.5` to `+2.3` `test*` pts; negative mean $\Delta_s$ on every rung). Even on convex `logreg` (`wd=0`), `LLM→Num` (`K=2`) reaches `0.6924` dev / `0.6704` `test*` vs `Num only` `0.6743` / `0.6558`. On `attn640`, `LLM→Num` (`K=3`) reaches `0.7167 ± 0.0128` dev / `0.6958 ± 0.0156` `test*` vs `Num only` `0.6814 ± 0.0088` / `0.6756 ± 0.0156` (`+3.53 ± 1.15` dev pts, `5/5` seeds; pooled McNemar on `test*` `b=957, c=1,141`, net `+184`, `p=6.40e-5`; `deepmlp` `K=3` pooled McNemar `b=619, c=825`, net `+206`, `p=6.53e-8`).
- **`K = 1–3` beats `K = 10`:** On `main` `mlp`, `LLM→Num` peaks at `K=2–3` (`0.6819`/`0.6837` dev, `0.6684`/`0.6677` test; $\Delta_s = -0.0174$/$-0.0170$ dev) and drops by `K=10` (`0.6766` dev / `0.6624` test) as extra rounds overfit the 128-sentence feedback set. On `logreg`, `K=2` (`0.6924` dev / `0.6704` `test*`) also edges `K=3` (`0.6901` / `0.6690`). On `deepmlp` and `attn640`, `K=3` nudges `LLM→Num` slightly higher (`0.6846 → 0.6892` and `0.7087 → 0.7167` dev) while `K=1–3` captures the constructive prior before feedback overfitting dominates.
- **Write-Interpretability vs. Read-Interpretability asymmetry:** From $\theta_0$, the editor writes clean, modular structures—including functional sinusoidal/linear `pos_emb` and negation-routing `W_Q`/`W_K` circuits on `attn640` (`0.6892`–`0.6915` dev standalone). From a gradient-trained `N_G(θ0)` (`Num→LLM`), however, Gemini made **0 edits to `pos_emb`, `W_Q`, `W_K`, `W_V`, and `b1` across all 10 `attn640` rounds (`5/5` seeds)**, instead globally rescaling `W2`/`b2` (`1.20×–2.40×`) and nudging `~513` token rows of `E` (`+24/−19` feedback, `+165/−144` dev = net `+21`, `+353/−328` `test*` = net `+25`). Across all rungs (`K=2`), H2 remains negative: `Num→LLM` consistently improves feedback (`+5` to `+15` net) while churning hundreds of dev/test predictions to near-zero net gain.

![scaling ladder](figures/ext_scaling_ladder.png)

### (b) Option C: Cross-Editor & Tool Pareto Benchmark (Pilot Seeds 100–102)

We benchmarked `gemini-4-neon` (`medium`, no tools and `numpy` capped at `8` calls/round) against `claude-opus-5-5` (`high`, no tools and `numpy`) on pilot seeds `100–102` (`Num only` baseline: `0.6716 ± 0.0024` dev, `0.6498 ± 0.0008` `test*`).

| Editor & Mode | `K` / Budget | `LLM only` (dev / `test*`) | `LLM→Num` (dev / `test*`) | `Num→LLM` (dev / `test*`) | Init USD | Out+Think Tok | Fwd (Sandbox) | Wall (s) |
|---|---|---|---|---|---|---|---|---|
| Claude `high` (no tools) | `K=2` | 0.6422±0.0030 / 0.6432±0.0052 | 0.6820±0.0063 / 0.6705±0.0080 | 0.6713±0.0063 / 0.6495±0.0022 | \$0.48 | 5,292 | 512 (0) | 50.4 |
| Claude `high` (no tools) | `K=3` | 0.6426±0.0033 / 0.6414±0.0059 | 0.6785±0.0134 / 0.6698±0.0047 | 0.6739±0.0067 / 0.6506±0.0035 | \$0.71 | 6,911 | 768 (0) | 66.3 |
| Claude `high` (`numpy`) | `K=1` (\$0.50) | 0.6487±0.0428 / 0.6496±0.0205 | 0.6915±0.0102 / 0.6784±0.0071 | 0.6716±0.0037 / 0.6509±0.0026 | \$0.40 | 6,792 | 283 (27) | 135.5 |
| Claude `high` (`numpy`) | `K=2` | 0.6514±0.0380 / 0.6458±0.0238 | **0.6957±0.0070** / 0.6766±0.0022 | 0.6724±0.0043 / 0.6517±0.0043 | \$0.67 | 9,184 | 576 (64) | 325.1 |
| Claude `high` (`numpy`) | `K=3` (\$1.00) | 0.6521±0.0390 / 0.6443±0.0249 | 0.6923±0.0106 / 0.6744±0.0034 | 0.6724±0.0035 / 0.6496±0.0067 | \$0.92 | 11,186 | 869 (101) | 436.3 |
| Neon `med` (no tools) | `K=1` (\$0.50) | 0.6682±0.0157 / 0.6564±0.0130 | **0.6942±0.0033** / 0.6736±0.0066 | 0.6743±0.0050 / 0.6522±0.0014 | \$0.31 | 14,787 | 256 (0) | 89.7 |
| Neon `med` (no tools) | `K=2` | 0.6697±0.0080 / 0.6520±0.0113 | 0.6896±0.0107 / 0.6681±0.0078 | 0.6720±0.0046 / 0.6515±0.0008 | \$0.62 | 30,015 | 512 (0) | 186.2 |
| Neon `med` (no tools) | `K=3` (\$1.00) | **0.6728±0.0053** / 0.6528±0.0070 | 0.6934±0.0161 / 0.6701±0.0071 | — | \$0.92 | 44,008 | 768 (0) | 274.4 |
| Neon `med` (`numpy`, cap 8) | `K=1` (\$1.00) | **0.6728±0.0123** / 0.6608±0.0058 | 0.6854±0.0024 / **0.6789±0.0047** | 0.6720±0.0020 / 0.6528±0.0050 | \$0.68 | 30,724 | 299 (43) | 194.3 |
| Neon `med` (`numpy`, cap 8) | `K=2` | **0.6728±0.0123** / **0.6636±0.0091** | 0.6793±0.0081 / 0.6729±0.0040 | 0.6743±0.0053 / 0.6524±0.0016 | \$1.33 | 58,711 | 640 (128) | 393.7 |
| Neon `med` (`numpy`, cap 8) | `K=3` | 0.6686±0.0109 / 0.6619±0.0069 | 0.6751±0.0120 / 0.6698±0.0044 | — | \$1.82 | 76,692 | 997 (229) | 537.3 |

- **Cross-editor Pareto:** In standalone editing (`LLM only`), Neon `medium` beats Claude `high` by `+2.1` to `+3.0` dev points (`0.673` vs `0.643` no-tools at `K=3`), matching gradient-trained `Num only` (`0.672`) with zero gradients while using `4.5×–6.4×` more output+thinking tokens (`44k–77k` vs `6.9k–11.2k` at `K=3`). In `LLM→Num`, Neon no-tools (`K=1..3`: `0.690–0.694` dev) matches Claude `numpy` (`0.692–0.696` dev). On iso-cost slices, `$0.50` excludes Neon `numpy` (`$0.68`/round), leaving Neon no-tools (`K=1`, `0.694` dev) and Claude `numpy` (`K=1`, `0.692` dev) on top; at `$1.00`, Claude `numpy` (`K=3`) and Neon no-tools (`K=3`) share the dev frontier (`0.692–0.693`), while Neon `numpy` (`K=1`) reaches the highest exploratory `test*` mean (`0.6789 ± 0.0047`).
- **`numpy` cap & audit:** Neon `numpy` hit the **8-execution cap in `11/15` rounds** (`9` had a 9th call refused; `2` stopped after call 8; `119` total calls, `26` errors including `7` blocked `import json`, `4` `np.random.default_rng` blocked `exec`, and `6` stateless `NameError`s), using `1,152` private sandbox forward-example equivalents (`76.8`/round). Manual review of all `31/119` `AUDIT_RE`-flagged calls (plus an expanded regex scan over the rest) found **0 violations** (feature/unit scans, hand-authored patch CE checks, and 1D scalar logit-multiplier derivatives/grids; no gradient descent or automated weight search). Notably, Neon `numpy` underperformed Neon no-tools on dev (`0.675–0.685` vs `0.690–0.694`) at double the cost (`$1.82` vs `$0.92` at `K=3`), as tool turns inflated input (`381.9k`/rd vs `28.7k`/rd) and encouraged tighter feedback fitting.

### (c) Surgical `attn640` Negation-Circuit Probe

Using `scripts/ext_attn_circuit_probe.py` and `scripts/ext_final_micro_checks.py` (5 seeds `0–4`, `results/ext_scale_attn640_gemini-4-neon/`), we tested whether Neon's editor-written attention actually performs compositional negation routing or merely acts as a residual scale factor:

- **Attention-mass survival:** On `dev_neg` (`n=200`), editor-built `T_2(θ0)` / `T_3(θ0)` concentrates **`0.296 ± 0.099`** / **`0.302 ± 0.106`** attention mass on `neg→sent` (`2.2×` uniform `0.136`), and **`0.575 ± 0.089`** / **`0.604 ± 0.113`** on a 48-pair minimal-pair negation suite (`0 [UNK]`, `2.3–2.4×` uniform `0.251`) with strong local distance selectivity (`0.770–0.803` adjacent vs `0.310–0.336` distant). Crucially, this routing **survives `G=1,000` AdamW intact** in `N_G(T_2)` / `N_G(T_3)` (`0.322 ± 0.073` / `0.330 ± 0.080` on `dev_neg`; `0.565 ± 0.073` / `0.583 ± 0.114` on minimal pairs; `0.693–0.702` adjacent vs `0.318–0.346` distant), whereas `N_G(θ0)` (`0.123`) and `T_2(N_G(θ0))` (`0.122`) stay below uniform.
- **Confound-free `Uniform 1/L` & `pos_emb=0` ablations:** Replacing attention weights with uniform `1/L` (preserving `W_V` magnitude and residual shape) drops `dev_neg` by **`+2.70` pts** on `N_G(T_2)` (`0.656 → 0.629`) and **`+3.80` pts** on `N_G(T_3)` (`0.663 → 0.625`)—and drops exploratory `test*_neg` (`n=371`) by **`+1.62` pts** on both (`0.6809 → 0.6647` and `0.6857 → 0.6695`)—versus `+0.40` pts on `dev_neg` and `-0.59` pts on `test*_neg` for `N_G(θ0)` (and `+0.40` / `-0.81` pts for `T_2(N_G)`). Zeroing `pos_emb` drops `T_2`/`T_3` on `dev_neg` (`+2.10`/`+1.60` pts) and `test*_neg` (`+3.02`/`+2.48` pts) and retains smaller `+0.92`/`+1.62` pt `test*_neg` drops after AdamW (`N_G(T_2)`/`N_G(T_3)`). Turning attention fully off (`use_attention=False`) drops `N_G(T_2)` / `N_G(T_3)` by `5.80` / `4.40` pts on `dev_neg` and drops overall dev to `0.6718` / `0.6649` (only matching bag-of-words MLP).
- **Margin-inflation finding:** On the 48 minimal pairs, `N_G(T_2)` / `N_G(T_3)` preserve nearly the full negation logit shift (`AlignedΔ = +1.991 ± 1.563` / `+1.935 ± 1.756`, vs `T_2` `+2.147` / `T_3` `+1.992` and `N_G(θ0)` `+0.242`), yet `DirFlip` falls (`0.358 → 0.083`, `0.321 → 0.075`) because AdamW nearly doubles unnegated base margins `|z_unneg|` (`2.479 → 4.515` at `K=2`; `2.538 → 4.693` at `K=3`).
- **Diagnostics & L2-SP unifying check:**
  - *Seed-3 `K=2` outlier (`Δ_s = +0.0103` dev):* Gemini set `‖W2(T_2)‖₂ = 27.41` (`~10×` Seeds 0/1/4) under `wd=0`, so `N_G(T_2)` peaked at step 200 (`0.7190` dev) before overfitting the 2,048 pool (`0.9312` pool acc, `0.7456` dev CE → `0.6743` dev at step 1,000).
  - *`0.01× lr` H3 retention dip:* In `4/5` seeds (`0, 2, 3, 4`), Gemini left `b2=[0,0]` and `b1≤0`, leaving `24%–32%` of dev sentences at exact `logit_diff == 0.0` (tie-breaking to `pred=0`); tiny `0.01×` updates flipped `85%–86%` of those ties in Seeds 2/4. On non-tie examples (`|Δz| ≥ 1e-6`), `0.01× lr` retention is monotonically highest (`0.996 ± 0.005` for `T_2`, `0.998 ± 0.003` for `T_3` vs `0.987` at `0.1×` and `0.911–0.924` at `1×`).
  - *L2-SP Plain (`λ ∈ {0, 0.1, 1.0, 5.0}`, `wd=0`):* Anchoring to `T_K(θ0)` with `λ=5` fixes Seed-3 overfitting (`0.6743 → 0.694` dev at `K=2`, dev CE `0.746 → 0.631`), shrinks `|z_unneg|` (`4.515 → 3.825`), boosts minimal-pair `DirFlip` (`0.083 → 0.125` at `K=2`; `0.075 → 0.100` at `K=3`), raises `K=2` dev to `0.7119 ± 0.0159` (`Δ_s = -0.0257 ± 0.0131`), lifts `dev_neg` (`0.656 → 0.664` at `λ=1`), and lifts exploratory `test*_neg` from `0.6809` to `0.6943` at `λ=5` (`K=2`).

![attn640 circuit probe](figures/ext_attn_circuit_probe.png)

### (d) Statistical Baselines & Semantic Permutation Control

Using `scripts/ext_random_baselines.py` (`results/ext_random_baselines/`), we evaluated 50 random initializations (`seeds 1000..1049`, `Num only`), `Best-of-M` (`M ∈ {5, 10, 50}`) random restarts, and `Perm→Num` (5 column/row permutations of `T_K(θ0)` per saved seed preserving all parameter norms and biases, `[UNK]` fixed on `attn640`):

| Rung / Editor (`K`) | 50-Seed `Num only` Dev (95th / max) | `LLM→Num` Dev (Pct / `z`) | Best-of-50 (fb CE / Dev CE) Dev | `Perm→Num` Dev | Paired `LLM→Num − Perm→Num` (Dev / Test or `test*`) |
|---|---|---|---|---|---|
| Rung 1: `logreg` Neon (`K=2`) | 0.6772±0.0039 (0.6823 / 0.6858) | 0.6924±0.0067 (**100%**, +3.90) | 0.6720 / 0.6743 | 0.5891±0.0102 | +0.1033±0.0151 (5/5+) / +0.0946±0.0122* (5/5+) |
| Rung 2a: `mlp` Claude (`K=2`) | 0.6695±0.0042 (0.6743 / 0.6766) | 0.6819±0.0114 (**100%**, +2.93) | 0.6743 / 0.6732 | 0.6616±0.0103 | **+0.0203±0.0147** (4/5+) / **+0.0272±0.0142** (5/5+) |
| Rung 2a: `mlp` Claude (`K=10`) | 0.6695±0.0042 (0.6743 / 0.6766) | 0.6766±0.0033 (**100%**, +1.68) | 0.6743 / 0.6732 | 0.6581±0.0103 | **+0.0185±0.0104** (5/5+) / **+0.0255±0.0054** (5/5+) |
| Rung 2b: `mlp` Neon (`K=2`) | 0.6695±0.0042 (0.6743 / 0.6766) | 0.6896±0.0107 (**100%**, +4.76) | 0.6743 / 0.6732 | 0.5541±0.0432 | +0.1356±0.0415 (3/3+) / +0.1255±0.0452* (3/3+) |
| Rung 3: `deepmlp` Neon (`K=2`) | 0.6711±0.0070 (0.6835 / 0.6869) | 0.6846±0.0131 (**98%**, +1.94) | 0.6686 / 0.6766 | 0.5742±0.0187 | +0.1105±0.0236 (5/5+) / +0.1076±0.0224* (5/5+) |
| Rung 4: `attn640` Neon (`K=2`) | 0.6753±0.0104 (0.6887 / 0.6938) | 0.7087±0.0207 (**100%**, +3.22) | 0.6778 / 0.6697 | 0.6313±0.0304 | +0.0774±0.0395 (5/5+) / +0.0723±0.0426* (5/5+) |
| Rung 4: `attn640` Neon (`K=3`) | 0.6753±0.0104 (0.6887 / 0.6938) | 0.7167±0.0128 (**100%**, +4.00) | 0.6778 / 0.6697 | 0.6302±0.0305 | +0.0865±0.0336 (5/5+) / +0.0748±0.0384* (5/5+) |

- **Not initialization luck:** Across every architecture, `LLM→Num` sits at the **98th–100th percentile** (`+1.68` to `+4.76 SD`) of 50 random-init `Num only` seeds on dev (`96th–100th` pct on test/`test*`) and beats `Best-of-50` random restarts selected by either feedback CE or oracle dev CE.
- **Semantic alignment & honest note on Neon's norm anti-prior:** On Claude `main` (`mlp`), where the editor alters only `10.2%–12.7%` of parameters and leaves 14 hidden units at small random init norms, `Perm→Num` performs within `0.6–1.0` pts of `Num only` (`0.6616`/`0.6581` vs `0.6679` dev), proving a clean **`+2.03` / `+1.85` dev (`+2.72` / `+2.55` frozen test) semantic-alignment advantage** without any scale penalty. On Neon (`logreg`, `mlp`, `deepmlp`, `attn640`), however, Neon rewrites `99.9%–100%` of weights with large cumulative L2 norms (`‖Δθ‖₂ = 18.39`, `18.30`, `25.18`, `62.24`); when randomly permuted across vocabulary features, these high-norm weights act as a strong wrong-sign anti-prior that drags `Perm→Num` `5.0–11.8` dev points *below* `Num only` (`0.554–0.631`). Thus, Neon's huge `+7.7` to `+13.6` pt `LLM→Num − Perm→Num` spread reflects **both** semantic feature alignment and this norm anti-prior penalty on `Perm→Num`.

![random baselines](figures/ext_random_baselines.png)

### (e) Low-Data Sample-Efficiency Curve

Using nested stratified training pools `pool_128 = feedback_idx ⊂ pool_256 ⊂ pool_512 ⊂ pool_1024 ⊂ pool_2048` (`scripts/ext_low_data.py`, `results/ext_low_data/`), we measured `Num only` vs `LLM→Num` at both fixed `G=1,000` and dev-CE early stopping (`g* ∈ {0, 50, 100, 200, 400, 600, 1000}`):

- **8×–16× label efficiency at `N = 128–256`:** Under dev-CE early stopping (`results/final_micro_checks.md` Block 2c), Neon `LLM→Num` (`K=2`) with just **`N=128` labels (`16×` fewer than `2,048`)** already beats full `N=2,048 Num only (G=1,000)` on dev across all 4 architectures:
  - `logreg`: `0.6885 ± 0.0033` (`g* = 40 ± 42`, `test* 0.6640`) vs `N=2,048 Num only` `0.6743` (`test* 0.6558`); at fixed `G=1,000`, `N=256` (`8×` fewer) reaches `0.6881 ± 0.0053` dev (`+0.0722` over `N=256 Num only`).
  - `mlp` (Neon `pilot`): `0.6885 ± 0.0153` (`g* = 167 ± 58`, `test* 0.6559`) vs `0.6716` (`test* 0.6498`); even at fixed `G=1,000`, `N=128` reaches `0.6789 ± 0.0064` dev (`+0.0776` over `N=128 Num only`).
  - `deepmlp`: `0.6823 ± 0.0111` (`g* = 170 ± 67`, `test* 0.6629`) vs `0.6722` (`test* 0.6511`); at fixed `G=1,000`, `N=256` (`8×` fewer) reaches `0.6865 ± 0.0091` dev (`+0.0507`).
  - `attn640`: `0.6993 ± 0.0149` (`g* = 120 ± 84`, `test* 0.6776`) vs `0.6814` (`test* 0.6756`); at `N=256` (`8×` fewer), `0.7087 ± 0.0221` dev (`+0.1138` over early-stopped `Num only`, `test* 0.6806`).
  - `mlp` (Claude `main`, `K=10`): at **`N=256` (`8×` fewer)**, early-stopped `LLM→Num` reaches `0.6679 ± 0.0127` dev (`g* = 320 ± 110`, `0.6718` best dev acc; `N=128` `g* = 60 ± 55`), matching `N=2,048 Num only` (`0.6679` dev).
- **Early-stop step `g*` shift:** Across every rung and low-data pool `N ≤ 512`, `LLM→Num` peaks substantially earlier (`g* = 40–360` at `N=128–512` for Neon, `60–480` for Claude `K=10`) than `Num only` (`200–1,000`), preventing overfitting before gradient training memorizes small pools; as `N → 2,048`, the gap narrows smoothly (`+2.2` to `+9.2` dev pts at `N=128` fixed `G=1,000` vs `+0.9` to `+3.5` at `N=2,048`).

![low-data sample efficiency](figures/ext_low_data_curve.png)

### (f) Optimizer Geometry Suite

Hyperparameters were tuned strictly on pilot dev (`seeds 100–102`, `K=5`, `results/ext_optimizers/`) and evaluated on `main` `mlp` (`K=2, 10`) and `logreg` (`G=1,000` and `G=4,000`):

| Method (`main` `mlp`, `K=10`, s0–4) | Dev `Num only` | Dev `LLM→Num` | Dev Gap (`Δ`) | Frozen Test `Num only` | Frozen Test `LLM→Num` | Frozen Test Gap (`Δ`) | H3 Dev Ret. |
|---|---|---|---|---|---|---|---|
| AdamW (`lr=3e-4, wd=0.01`) | 0.6679 ± 0.0043 | 0.6766 ± 0.0033 | +0.0087 ± 0.0060 | 0.6523 ± 0.0019 | 0.6624 ± 0.0032 | +0.0101 ± 0.0036 | 86.0% ± 0.5% |
| SGD + Momentum (`0.9, lr=0.03, wd=0.01`) | 0.6654 ± 0.0182 | 0.6631 ± 0.0178 | -0.0023 ± 0.0061 | 0.6427 ± 0.0144 | 0.6433 ± 0.0154 | +0.0005 ± 0.0037 | 79.7% ± 2.8% |
| MeZO (`G_fwd=1,000` / 500 iters, `lr=0.01`) | 0.5094 ± 0.0005 | 0.6507 ± 0.0103 | **+0.1413 ± 0.0104** | 0.4991 ± 0.0006 | 0.6361 ± 0.0148 | **+0.1371 ± 0.0144** | 90.7% ± 6.3% |
| MeZO (`G_fwd=5,000`, `T5-lr=0.003`) | 0.5089 ± 0.0005 | 0.6505 ± 0.0154 | **+0.1415 ± 0.0154** | 0.4991 ± 0.0002 | 0.6357 ± 0.0138 | **+0.1366 ± 0.0138** | 94.4% ± 2.9% |
| AdamW + L2-SP Plain (`λ=1, wd=0`) | 0.6693 ± 0.0044 | 0.6780 ± 0.0042 | +0.0087 ± 0.0030 | 0.6521 ± 0.0035 | 0.6652 ± 0.0047 | +0.0132 ± 0.0047 | 86.4% ± 2.4% |
| Muon `W1` only (`lr=0.003`, `W2/b` AdamW) | 0.6670 ± 0.0082 | **0.6821 ± 0.0042** | +0.0151 ± 0.0088 | 0.6454 ± 0.0070 | **0.6664 ± 0.0087** | +0.0211 ± 0.0105 | 83.0% ± 2.4% |
| Muon `W1+W2` (`T5-lr=0.003`, `b` AdamW) | 0.6674 ± 0.0104 | 0.6725 ± 0.0082 | +0.0050 ± 0.0157 | 0.6462 ± 0.0046 | 0.6606 ± 0.0047 | +0.0144 ± 0.0067 | 84.7% ± 2.7% |

- **SGD+Momentum reversal & unit-survival mechanism (`final_micro_checks.md` Block 3):** Unpreconditioned `SGD+Mom(0.9)` erases the `LLM→Num` advantage (`-0.0016` dev at `K=2`, `-0.0023` at `K=10`; frozen test `0.6431` / `0.6433` vs AdamW `0.6684` / `0.6624`). Measuring unit survival at `K=10` (`K=2` 4 edited seeds `0,1,2,4`, since Seed 3 had `T_2 == θ0`) reveals why: AdamW's per-coordinate `1/√v` scaling preserves the top-2 LLM lexicon units almost untouched (`W1` cosine `0.996 ± 0.002`, norm ratio `1.005 ± 0.007`; `K=2` edited `0.997 ± 0.001`, `1.004 ± 0.008`) while growing the 14 untrained units (`2.201×` norm, `W1` cosine `0.449`). SGD+Mom instead shrinks **both** the top-2 LLM units (`W1` cosine `0.554 ± 0.032`, norm ratio `0.210 ± 0.047`; `K=2` edited `0.569 ± 0.025`, `0.191 ± 0.028`) and the remaining 14 units (`norm ratio 0.145 ± 0.046`) under uniform `wd=0.01` and isotropic gradient steps.
- **Backprop-free `LLM → MeZO` (`+14.1` pts):** Zeroth-order SPSA (`ε=1e-3`, 0 backprop) stalls at chance from random $\theta_0$ even at `G_fwd=5,000` (`0.5094` dev / `0.4991` test), whereas starting from `T_{10}(θ0)` improves `0.6326 → 0.6507` dev (`0.6261 → 0.6361` test, `+14.1` dev pts over `θ0` MeZO, `5/5` seeds, `90.7%–94.6%` H3 retention—still `~2.6` pts below backprop AdamW).
- **Muon `W1` vs `W1+W2`:** Matrix orthogonalization via Muon on `W1` only (`lr=0.003`, with `W2/b` on AdamW) matches or slightly edges AdamW (`0.6826 ± 0.0171` dev at `K=2`; `0.6821 ± 0.0042` dev / `0.6664 ± 0.0087` frozen test at `K=10`, `5/5` wins over Muon `Num only`), whereas also orthogonalizing the `2×16` readout `W2` (`W1+W2`) hurts performance (`0.6725` dev at `lr=0.003`, `0.6601` at `θ0`-tuned `lr=0.01`).
- **L2-SP across `mlp`, `logreg` `G=4,000`, and `attn640`:** Anchoring weights to $T_K(\theta_0)$ (`λ=1`) lifts `main` `mlp` `K=2` H3 retention (`77.7% → 80.2%`) and low-data `N=256` accuracy (`+0.4` dev / `+0.3–0.4` test pts at `K=2/10`), though at `K=2, N=2048` standard AdamW stays slightly higher (`0.6819` vs `0.6780` dev). On convex `logreg` pushed to `G=4,000` (`wd=0`), standard AdamW overfits (`Num only` `0.6743 → 0.6608` dev, `LLM→Num` `0.6924 → 0.6856`), whereas L2-SP (`λ=1`) preserves `LLM→Num` at `0.6901 ± 0.0079` dev / `0.6684 ± 0.0067` `test*` (`+0.0294` dev / `+0.0204` `test*` over Std AdamW `Num only`). Combined with the `attn640` check (`λ=5` resolving Seed-3 overfitting and boosting `DirFlip` and `test*_neg`), L2-SP acts as a principled regularizer whenever `wd=0` or small-pool overfitting threatens the LLM prior.

![optimizer geometry](figures/ext_optimizers.png)

### Exploratory Caveats & Scope Limits

- **Unmeasured within-seed editor sampling variance:** Each `(seed, trajectory)` ran once per editor/setting; seed-level SDs capture variation across seeds, not across repeated stochastic LLM trajectories from the same $\theta_0$ (planned as optional Option D). Many `1–2` point differences (e.g., `K=2` vs `K=3`, Option C cross-editor tool variants, `mlp` L2-SP vs AdamW) remain within `~1–2` SDs and should be read as hints.
- **640-vocab representation confound (`attn640`):** Rung 4 changes both architecture (attention) and vocabulary (`640` words vs `256` TF-IDF), which alone raises `Num only` from `0.668–0.672` to `0.6814` dev / `0.6756` `test*`. The ablation (`Normal − Uniform 1/L`) isolates the attention-routing effect within `attn640`, not across vocabularies.
- **Other scaling confounds:** Rung 1 (`logreg`) is convex under `wd=0` (its `LLM→Num` gain comes from faster/better-scaled convergence at `G=1,000` and implicit regularization vs `G=4,000` overfitting); prompt lengths grow from `6.8k` (`logreg`) to `40.9k` tokens/round (`attn640`); and non-`main` test evaluations are exploratory (`test*`).

Full tables and scripts: [results/overnight_digest.md](results/overnight_digest.md), [results/zero_dollar_digest.md](results/zero_dollar_digest.md), [results/final_micro_checks.md](results/final_micro_checks.md), [results/ext_scale_attn640_gemini-4-neon/circuit_probe.md](results/ext_scale_attn640_gemini-4-neon/circuit_probe.md), [results/ext_random_baselines/tables.md](results/ext_random_baselines/tables.md), [results/ext_low_data/tables.md](results/ext_low_data/tables.md), and [results/ext_optimizers/tables.md](results/ext_optimizers/tables.md).

