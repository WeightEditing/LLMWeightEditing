# Does the order of editing and training matter for each editor?

Statistical supplement to [When Should a Language Model Edit a Sentiment Classifier’s Weights?](REPORT.md)

**Gemini** benefited most consistently from editing first. **Astra** had a smaller estimated advantage that varied by evaluation split. **Claude** favored editing first in the original five-seed study, with uncertainty about the effect on new sentences. The matched development comparisons do not establish that ordering matters more for Gemini than for Astra.

We report each editor and classifier separately. For seed $s$, $D_s$ is the accuracy of **LLM → Num** minus **Num → LLM**, in percentage points (pp). Both orders use the same seed, number of proposals and 1,000 AdamW steps. All two-round ($K=2$) comparisons use archived trajectory prefixes. Claude’s ten-round experiment remains separate. Test† denotes reuse of the test examples. The editor-specific analyses and correction families were chosen after inspecting results.

For all six pairwise comparisons within each eight-seed setting, see Section 7 and the [full table](results/report_pairs/test.csv). Section 8 examines which predictions changed, class recall, the decision threshold and checkpoint selection.

## 1. Claude Opus 5.5

### Original ten-round experiment on R2

For the same seed and sentence, subtract the indicator of a correct prediction after editing last from that after editing first. Averaging these differences over sentences gives each seed’s order effect. The five test differences were +1.26, +0.82, +0.77, +1.37 and +0.93 pp. Omitting each seed in turn leaves a mean between +0.95 and +1.10 pp.

| Source of variation | Method | Result |
|---|---|---|
| Seeds, test sentences fixed | Exact two-sided sign flip of five paired seed means | $p=0.0625$ |
| Seeds, test sentences fixed | Paired Student $t$ test, 4 degrees of freedom | $p=0.0010$, 95% interval [0.70, 1.37] pp |
| Sentences, fitted classifiers fixed | Exact sign flip of the 1,821 sentence totals | $p=0.0442$ |
| Seeds only | Paired percentile bootstrap | 95% interval [0.82, 1.24] pp |
| Sentences only | Paired percentile bootstrap | 95% interval [0.03, 2.02] pp |
| Seeds and sentences | Paired crossed percentile bootstrap | **95% interval [−0.08, 2.13] pp** |

The small variation among the five seed differences produces a large $t$ statistic under the normal model. The exact seed test has only 32 sign assignments, and two are as extreme as the observation. The sentence test fixes the fitted classifiers. It flips each sentence’s signed sum across all seeds together, under independent sign symmetry across sentences. The computation convolves binomial probabilities grouped by absolute sum. Treating the 9,105 predictions as independent would ignore both sources of dependence.

For joint uncertainty we used 50,000 draws, sampling seed IDs and sentence IDs with replacement and evaluating their Cartesian product. Every method used the same draws. This follows the crossed resampling approach of [Owen (2007)](https://doi.org/10.1214/07-AOAS122). The limits are pointwise percentile estimates. They do not account for new training pools, domains, editor versions or all sources of editor randomness. With five seeds, tail estimates remain approximate. Increasing the draw count from the original 10,000 shifted the lower endpoint from −0.04 to −0.08 pp without changing the interpretation.

### Two-round prefix on R2

Editing first led the other three methods on development and Test†. These five runs are prefixes of the same trajectories used above. They do not add five independent replications.

| Rung | Split | First / last (%) | Gain [95% interval], pp | Wins | Raw $p$ | Holm by split | Holm, both splits and averages |
|---|---|---:|---:|---:|---:|---:|---:|
| R2 | Dev | 68.19 / 66.44 | +1.74 [0.07, 3.81] | 5/5 | 0.06250 | 0.06250 | 0.12500 |
| R2 | Test† | 66.84 / 65.55 | +1.30 [−0.02, 2.92] | 4/5 | 0.12500 | 0.12500 | 0.12500 |

## 2. Gemini 4 Neon

Editing first had the highest mean accuracy among the four configurations on every rung and both splits. It beat editing last in 21 of 24 development pairs and 23 of 24 Test† pairs. These counts reuse seed IDs across rungs.

| Rung | Split | First / last (%) | Gain [95% interval], pp | Wins | Raw $p$ | Holm by split | Holm, both splits and averages |
|---|---|---:|---:|---:|---:|---:|---:|
| R1 | Dev | 69.24 / 67.18 | +2.06 [0.30, 3.90] | 5/5 | 0.06250 | 0.14062 | 0.31250 |
| R1 | Test† | 67.04 / 65.55 | +1.49 [0.07, 3.06] | 5/5 | 0.06250 | 0.18750 | 0.31250 |
| R2 | Dev | 68.96 / 67.20 | +1.76 [−0.54, 4.01] | 3/3 | 0.25000 | 0.25000 | 0.50000 |
| R2 | Test† | 66.81 / 65.15 | +1.67 [0.04, 3.44] | 3/3 | 0.25000 | 0.26562 | 0.50000 |
| R3 | Dev | 68.97 / 67.17 | +1.79 [−0.46, 4.06] | 6/8 | 0.04688 | 0.14062 | 0.28125 |
| R3 | Test† | 67.28 / 65.18 | +2.09 [0.65, 3.55] | 8/8 | 0.00781 | 0.03125 | 0.09375 |
| R4 | Dev | 71.29 / 69.21 | +2.08 [−0.11, 4.34] | 7/8 | 0.03125 | 0.12500 | 0.21875 |
| R4 | Test† | 69.77 / 68.31 | +1.46 [−0.69, 3.59] | 7/8 | 0.13281 | 0.26562 | 0.39844 |

**What changed with the extra seeds?** The [three additional seeds](LAB_NOTEBOOK.md#L255) all favored editing first on R3 and R4. Raw development $p$ changed from 0.3125 to 0.046875 on R3 and from 0.125 to 0.03125 on R4. Neither cleared 0.05 after Holm correction across the four development rungs. On Test†, R3 won on all eight seeds and cleared the split-specific correction. Its adjusted $p$ rose to 0.09375 when we included both splits and the additional Gemini averages below. The exact tests assume a fixed sample size and make no allowance for decisions to extend sampling after viewing scores.

**Gemini averages.** The four-rung estimate gives R1–R4 equal weight. The other rows assess sensitivity to excluding the pilot and to restricting the comparison to R3 and R4. The R2 pilot uses only three seeds, yet contributes one quarter of the full estimate. Excluding it changes the mean little and removes three independent seed IDs.

| Rungs | Split | Gain [95% interval], pp | Positive seed IDs | Raw $p$ | Holm, both splits and rungs |
|---|---|---:|---:|---:|---:|
| R1–R4 | Dev | +1.92 [0.42, 3.46] | 11/11 | 0.00098 | 0.01367 |
| R1–R4 | Test† | +1.68 [0.55, 2.85] | 11/11 | 0.00098 | 0.01367 |
| R1, R3, R4 | Dev | +1.98 [0.52, 3.52] | 8/8 | 0.00781 | 0.09375 |
| R1, R3, R4 | Test† | +1.68 [0.54, 2.89] | 8/8 | 0.00781 | 0.09375 |
| R3, R4 | Dev | +1.94 [0.14, 3.78] | 7/8 | 0.02344 | 0.18750 |
| R3, R4 | Test† | +1.77 [0.42, 3.17] | 7/8 | 0.01562 | 0.14062 |

## 3. GPT-6.2 Astra

Astra favored editing first over editing last in six of eight development pairs on each rung and five of eight on Test†. On R3 Test†, the standalone editor exceeded editing first by 1.04 pp. On R4 development the standalone lead was just one correct prediction across eight seeds (0.014 pp). The two hybrids answer a different question from whether training adds value to the standalone editor.

| Rung | Split | First / last (%) | Gain [95% interval], pp | Wins | Raw $p$ | Holm by split | Holm, both splits and averages |
|---|---|---:|---:|---:|---:|---:|---:|
| R3 | Dev | 67.95 / 67.14 | +0.80 [−0.77, 2.48] | 6/8 | 0.06250 | 0.09375 | 0.25000 |
| R3 | Test† | 65.66 / 65.30 | +0.36 [−0.81, 1.61] | 5/8 | 0.25781 | 0.46875 | 0.46875 |
| R4 | Dev | 70.90 / 69.71 | +1.19 [−0.89, 3.21] | 6/8 | 0.04688 | 0.09375 | 0.23438 |
| R4 | Test† | 70.06 / 69.62 | +0.44 [−1.04, 1.94] | 5/8 | 0.23438 | 0.46875 | 0.46875 |

**Astra average.** When R3 and R4 receive equal weight, six seed IDs favor editing first on development and two tie. The exact seed test conditions on these sentences. Resampling sentences as well as seeds gives an interval that includes zero. On Test† there are six positive blocks, one tie and one negative block. The first five Astra runs were counted once in the eight-seed series.

| Rungs | Split | Gain [95% interval], pp | Positive seed IDs | Raw $p$ | Holm, both splits and rungs |
|---|---|---:|---:|---:|---:|
| R3, R4 | Dev | +1.00 [−0.28, 2.29] | 6/8 | 0.03125 | 0.18750 |
| R3, R4 | Test† | +0.40 [−0.55, 1.38] | 6/8 | 0.14062 | 0.42188 |

## 4. Does the ordering effect differ between editors?

On R3 and R4 the starting weights, AdamW baselines and first prompts match byte for byte between Gemini and Astra for seeds 0–7. We use the paired interaction $D_{s,\mathrm{Gemini}} - D_{s,\mathrm{Astra}}$ within each rung. A positive value means a larger advantage for editing first with Gemini. Comparing two separate $p$ values cannot test this difference. The Claude main study uses R2 seeds 0–4, whereas Gemini’s R2 pilot uses 100–102. A separate Claude pilot shares those IDs but used a different prompt horizon and informed tuning. We do not rank Claude against the other editors.

| Rung | Split | Difference [95% interval], pp | Gemini larger | Raw $p$ | Holm over four | Holm over 22 |
|---|---|---:|---:|---:|---:|---:|
| R3 | Dev | +0.99 [−1.29, 3.24] | 6/8 | 0.08594 | 0.25781 | 0.78125 |
| R3 | Test† | +1.74 [0.14, 3.28] | 8/8 | 0.00781 | 0.03125 | 0.17188 |
| R4 | Dev | +0.89 [−1.58, 3.37] | 6/8 | 0.34375 | 0.67188 | 1.00000 |
| R4 | Test† | +1.02 [−1.17, 3.30] | 7/8 | 0.33594 | 0.67188 | 1.00000 |

The R3 Test† interaction is sensitive to the comparison family. The [broader 22 paired tests](results/report_inference/editor_comparisons.csv) also cover standalone accuracy, each hybrid, training gains and step-100 performance. That archive uses Astra minus Gemini, so the signs are reversed here. Neither development interaction is significant even before correction.

### Which editor had higher accuracy under each procedure?

Each cell names the editor with higher mean accuracy and its lead in percentage points over the other editor. The eight starts are paired in each row. Num alone is identical by design. These are descriptive rankings. None of the direct comparisons passed Holm correction across the 22 paired tests.

| Rung | Split | LLM only | LLM → Num | Num → LLM |
|---|---|---:|---:|---:|
| R3 | Dev | Astra +0.82 | Gemini +1.02 | Gemini +0.03 |
| R3 | Test† | Astra +0.90 | Gemini +1.62 | Astra +0.12 |
| R4 | Dev | Astra +1.92 | Gemini +0.39 | Astra +0.50 |
| R4 | Test† | Astra +2.44 | Astra +0.29 | Astra +1.30 |

**A larger ordering effect does not guarantee a better classifier.** On R4 Test†, Astra’s edit-first accuracy was 70.06% versus Gemini’s 69.77%. Gemini had the larger order effect because its edit-last accuracy was lower (68.31% versus 69.62%). On R3 Test†, Gemini led after editing first (67.28% versus 65.66%) and Astra led with the editor alone (66.69% versus 65.79%).

## 5. Configuration rankings

Only Claude at ten rounds uses the original test endpoint. All other test rankings are exploratory. Rankings use mean accuracy from the unrounded correct counts. **First** means LLM → Num, **Last** means Num → LLM, **LLM** is editing alone and **Num** is AdamW alone. A rank is descriptive. It makes no significance claim for adjacent configurations.

| Editor | Rung | Rounds | Development | Test |
|---|---|---:|---|---|
| Claude | R2 | 2 | First > Num > Last > LLM | First > Last > Num > LLM |
| Claude | R2 | 10 | First > Last = Num > LLM | First > Num > Last > LLM |
| Gemini | R1 | 2 | First > LLM > Num > Last | First > LLM > Num > Last |
| Gemini | R2 | 2 | First > Last > Num > LLM | First > LLM > Last > Num |
| Gemini | R3 | 2 | First > Last > Num > LLM | First > LLM > Last > Num |
| Gemini | R4 | 2 | First > Last > LLM > Num | First > Last > Num > LLM |
| Astra | R3 | 2 | First > LLM > Last > Num | LLM > First > Last > Num |
| Astra | R4 | 2 | LLM > First > Last > Num | First > LLM > Last > Num |

## 6. Inference and reproducibility

![Development accuracy of editing first minus editing last with pointwise 95% intervals](figures/paper_order.png)

- **Rung tests.** Exact two-sided tests enumerate signs of paired correct-count differences, preserving magnitudes and ties. With $m$ nonzero differences the smallest attainable $p$ is $2^{1-m}$. With five pairs it is 0.0625. Holm adjustment across rungs is separate for each editor and split, covering four Gemini, two Astra and one Claude comparison. No individual development result cleared 0.05.
- **Averages within each editor.** For $C$ rungs, seed $s$ contributes $b_s = \sum_{c:\,s\in c} D_{cs}/(C n_c)$ where $n_c$ is the number of seeds on rung $c$. We flip one sign per distinct ID, assuming independent, jointly sign-symmetric seed blocks under the null. Gemini has 11 IDs across four rungs and Astra has eight across two. Neither average includes a different editor. These are estimates for the observed classifiers and training pool.
- **Broader sensitivity check.** We apply Holm separately within each editor across both splits and all its two-round ordering tests. Gemini has 14 tests (four rungs and three averages on each split), Astra six (two rungs and one average per split), Claude two (one rung per split). This check excludes the ten-round Claude endpoint. The post hoc families cannot establish confirmatory significance.
- **Uncertainty.** Pointwise 95% intervals use 50,000 crossed bootstrap draws of seed IDs and sentences. Within an editor, IDs are resampled among IDs covering identical rungs. Matched methods share all draws. On Gemini R3 Test†, one replayed prediction differed from the archive. We report archived point estimates and sign tests with replayed intervals. The discrepancy changes the R3 mean by less than 0.007 pp and leaves the ordering tests unchanged.
- **Reproduction.** From the repository root, run `.venv/bin/python scripts/report_by_editor.py` using the saved [per-seed data](results/report_analysis/per_seed.csv), [crossed intervals](results/report_inference/crossed.csv) and correctness matrices. See the [lab notebook](LAB_NOTEBOOK.md) for plotting, verification and PDF commands.

[Per-editor rung statistics and rankings](results/report_by_editor/rungs.csv) · [Averages](results/report_by_editor/panels.csv) · [Seed contributions](results/report_by_editor/blocks.csv) · [Omissions](results/report_by_editor/omissions.csv) · [Direct comparisons](results/report_by_editor/interactions.csv)

## 7. All four procedures on the deep MLP and attention classifier

The accuracy rankings in Section 5 conceal uncertainty. Here we compare all six pairs on the same eight seeds and 1,821 reused test sentences. Each row gives the **first method minus the second**, in percentage points. The 95% interval resamples seeds and sentences. The exact two-sided test and Holm corrections use seed differences at fixed sentences.

**How to read the corrections.** Holm 6 compares all six pairs for one editor on one architecture. Holm 12 includes the same editor’s pairs from both architectures without averaging the outcomes. Section 2 instead asks about a single contrast across four Gemini rungs. The adjusted probabilities differ because the questions differ. All comparison families were chosen retrospectively.

**Comparing with standard training.** Figure 2 in the paper uses AdamW from random initialization (Train only) as the common baseline. Both hybrids add two LLM proposals to the same 1,000 updates. Edit only uses 128 feedback labels and skips gradient training. Of twelve comparisons against Train only, five pass the within-setting correction. Those are Gemini R3 Edit first, Astra R3 Edit only, and all three Astra R4 alternatives. None passes Holm correction across twelve comparisons per editor.

![Editing first versus editing last and editing alone for Gemini and Astra on R3 and R4](figures/paper_continuation.png)

**What do the two stages contribute?** Panel a measures the effect of reversing the order at matched budgets. Panel b measures the gain from adding training to the edited classifier. Points show paired Test† accuracy differences in percentage points. Intervals resample seeds and sentences. These comparisons answer different questions from the gains over Train only.

### Gemini R3

Editing first beat all alternatives on every seed.

| Comparison | Gain [95% interval], pp | Wins | Raw $p$ | Holm 6 | Holm 12 |
|---|---:|---:|---:|---:|---:|
| Edit first vs. Train only | +2.29 [0.73, 3.88] | 8/8 | 0.0078 | **0.0469** | 0.0938 |
| Edit last vs. Train only | +0.20 [−0.71, 1.10] | 6/8 | 0.2188 | 0.4375 | 0.6641 |
| Edit only vs. Train only | +0.81 [−1.35, 2.91] | 7/8 | 0.0469 | 0.1406 | 0.3516 |
| Edit first vs. Edit only | +1.48 [0.09, 3.02] | 8/8 | 0.0078 | **0.0469** | 0.0938 |
| Edit last vs. Edit only | −0.61 [−2.57, 1.43] | 2/8 | 0.2266 | 0.4375 | 0.6641 |
| Edit first vs. Edit last | +2.09 [0.65, 3.55] | 8/8 | 0.0078 | **0.0469** | 0.0938 |

### Gemini R4

Editing first led in mean accuracy. No adjusted pair cleared 0.05.

| Comparison | Gain [95% interval], pp | Wins | Raw $p$ | Holm 6 | Holm 12 |
|---|---:|---:|---:|---:|---:|
| Edit first vs. Train only | +2.13 [−0.01, 4.23] | 7/8 | 0.0391 | 0.2344 | 0.3516 |
| Edit last vs. Train only | +0.68 [−0.32, 1.73] | 6/8 | 0.0469 | 0.2344 | 0.3516 |
| Edit only vs. Train only | −0.11 [−2.48, 2.26] | 3/8 | 0.8203 | 0.8203 | 0.8203 |
| Edit first vs. Edit only | +2.24 [0.05, 4.23] | 7/8 | 0.0391 | 0.2344 | 0.3516 |
| Edit last vs. Edit only | +0.79 [−1.61, 3.10] | 7/8 | 0.1484 | 0.3984 | 0.6641 |
| Edit first vs. Edit last | +1.46 [−0.69, 3.59] | 7/8 | 0.1328 | 0.3984 | 0.6641 |

### Astra R3

Editing alone beat training alone across seeds. The crossed interval includes zero.

| Comparison | Gain [95% interval], pp | Wins | Raw $p$ | Holm 6 | Holm 12 |
|---|---:|---:|---:|---:|---:|
| Edit first vs. Train only | +0.67 [−0.34, 1.77] | 7/8 | 0.0234 | 0.0781 | 0.1406 |
| Edit last vs. Train only | +0.32 [−0.60, 1.23] | 7/8 | 0.0703 | 0.1406 | 0.3516 |
| Edit only vs. Train only | +1.71 [−0.47, 3.90] | 8/8 | 0.0078 | **0.0469** | 0.0938 |
| Edit first vs. Edit only | −1.04 [−3.03, 0.97] | 1/8 | 0.0156 | 0.0781 | 0.1250 |
| Edit last vs. Edit only | −1.39 [−3.47, 0.69] | 1/8 | 0.0156 | 0.0781 | 0.1250 |
| Edit first vs. Edit last | +0.36 [−0.81, 1.61] | 5/8 | 0.2578 | 0.2578 | 0.7031 |

### Astra R4

All three methods with editing beat training alone on every seed.

| Comparison | Gain [95% interval], pp | Wins | Raw $p$ | Holm 6 | Holm 12 |
|---|---:|---:|---:|---:|---:|
| Edit first vs. Train only | +2.42 [0.55, 4.30] | 8/8 | 0.0078 | **0.0469** | 0.0938 |
| Edit last vs. Train only | +1.98 [0.70, 3.32] | 8/8 | 0.0078 | **0.0469** | 0.0938 |
| Edit only vs. Train only | +2.33 [0.11, 4.54] | 8/8 | 0.0078 | **0.0469** | 0.0938 |
| Edit first vs. Edit only | +0.10 [−1.53, 1.68] | 3/8 | 0.8125 | 0.8125 | 0.8125 |
| Edit last vs. Edit only | −0.34 [−2.16, 1.50] | 1/8 | 0.0938 | 0.2812 | 0.3750 |
| Edit first vs. Edit last | +0.44 [−1.04, 1.94] | 5/8 | 0.2344 | 0.4688 | 0.7031 |

**Why the wider correction changes the finding.** All seven contrasts that passed Holm 6 had the same minimum raw probability, $2/256=0.0078125$. Holm 12 begins at $0.05/12=0.00417$, which is unattainable with eight seeds. The [complete data](results/report_pairs/test.csv) include differences in correct counts for each seed, ties, leave-one-out ranges and replayed probabilities. The one-prediction replay discrepancy changed no exact probability.

## 8. What changes after the editor stops?

### Shared decisions and class recall

We compare Edit first against Edit only. The [per-seed transitions](results/report_decisions/changes.csv) identify newly correct and newly incorrect predictions. We classify sentences by gold sentiment using the original SST split. Eight seeds produce eight observations of the same sentence, so the counts describe behavior and are not independent evaluation units.

| Test† classifier | Editor | Errors fixed | New errors | Net correct | Predictions changed |
|---|---|---:|---:|---:|---:|
| R3 | Gemini | 1,398 | 1,183 | +215 | 17.7% |
| R3 | Astra | 1,619 | 1,770 | −151 | 23.3% |
| R4 | Gemini | 1,545 | 1,218 | +327 | 19.0% |
| R4 | Astra | 1,041 | 1,027 | +14 | 14.2% |

The R3 Gemini net count is +216 in the archived scores and +215 in replay. Only replay provides sentence identities. The [matched decision analysis](results/report_decisions/shared.csv) uses the same qualifying sentence indices for the two editors within a seed. In binary classification, equality of correctness implies equality of predictions. For each seed we retain examples on which the editors agree against Train only. For each starting outcome we estimate the fraction correct after training and then average those fractions across seeds. Each of 50,000 bootstrap draws shares sentence indices between editors and recomputes the conditional denominators. The [seed-level rates](results/report_decisions/shared_seeds.csv) also show the R3 asymmetry on development data. These are conditional descriptions of a selected subset.

### Could adjusting a threshold reproduce the Astra R4 shift?

We predicted positive when the positive logit minus the negative logit exceeded a threshold. Separately for each seed, we selected the threshold on the untrained edited classifier that most closely reproduced the hybrid’s fraction of development predictions labeled positive. Equal-distance choices favored the cut nearest zero. Identical scores force some sentences to change label together. The target came from the trained model, so this is a diagnostic, not an estimate of a deployable shortcut.

| Astra R4 procedure | Predicted positive | Positive recall | Negative recall | Accuracy | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Edit only | 39.26% | 59.24% | 80.65% | 69.96% | 0.776 |
| Change threshold only | 54.02% | 73.18% | 65.09% | 69.13% | 0.776 |
| Edit first | 52.00% | 72.10% | 68.02% | 70.06% | 0.785 |

The [threshold analysis](results/report_decisions/threshold.csv) reproduces 1,361 of the hybrid’s 2,068 changes (65.8%). It misses 707 changes and introduces another 788. ROC AUC measures how often a positive example outranks a negative example, with ties receiving half credit. The logit ranking improved on all eight test seeds after training. This observation does not establish calibration or a particular internal mechanism.

### Limited labels and checkpoint selection

For each rule we applied the same selection procedure to each arm independently. The [stopping-rule comparison](results/report_stopping/summary.csv) uses the [archived curves](results/ext_low_data/summary.json). A common step minimizes mean development CE across seeds. Per-seed selection minimizes each seed’s development CE. Ties favor higher development accuracy and then the earlier checkpoint. A zero-step choice retains the original edited classifier.

| Rung | Fixed at 1,000 | Common step | Per-seed step | Per-seed gain over Edit only |
|---|---:|---:|---:|---:|
| R1 | −2.21 | +0.82 | +0.82 | +0.11 |
| R2 | −1.06 | +0.59 | +0.60 | +0.38 |
| R3 | −1.65 | +1.11 | +0.85 | +0.44 |
| R4 | −3.16 | −0.65 | +0.03 | +0.14 |

The first three columns give Gemini’s Test† advantage in pp for Edit first on 128 labels relative to Train only on 2,048 labels. The last column isolates the contribution of training on those 128 examples. On R4 the per-seed 128-label model won only three of eight comparisons against full-data Train only. With a common step, the best development choice for the 128-label arm was step 50. See [the selected steps](results/report_stopping/per_seed.csv). No new labels were sampled.

### Additional controls

- [Feature permutations](results/report_lexical/summary.csv) and [retraining](results/report_lexical/retrained.csv) distinguish use of feature names from recovery after a mismatch. The first five of 50 permutations per checkpoint underwent retraining.
- [Uniform attention](results/report_diagnostics/r4_attention.csv) replaces learned attention with uniform weights over nonpadding tokens. On Test† the mean effect of learned weighting was +0.47 pp for Gemini and −0.43 pp for Astra. These small, opposing differences do not support a general mechanism for negation.
- [Optimizer controls](results/final_micro_checks.json) track the highest-norm first-layer rows immediately after editing. [Learning-rate controls](results/report_inference/hypotheses_rates.csv) track preservation of correct predictions. Weight similarity and correctness retention measure different properties.
- [Proposal outcomes and costs](results/report_diagnostics/edits.csv) cover the two-round comparison. For Astra the full eight-seed runs also include a third initial proposal. The [full log](logs/astra_r3_r4_n8.log) records 80 responses at an estimated USD 22.74.
