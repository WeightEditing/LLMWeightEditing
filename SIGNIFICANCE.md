# How strong is the evidence for editing before training?

Statistical supplement to [When Should a Language Model Edit a Sentiment Classifier’s Weights?](REPORT.md)

**Main result.** The original Claude comparison favored editing first on all five seeds. Its gain of 1.03 percentage points (pp) was consistent across seeds but uncertain across sentences. The two-sided exact seed test gave $p=0.0625$, and a 95% interval resampling both seeds and sentences included zero. The seven follow-up comparisons also favored editing first on average in every row. None individually met the 5% threshold after correction. Their aggregate provides exploratory evidence that depends on how the testing family is defined.

All analyses use the existing SST training sample. We did not request new completions. The test split was reused after the original ten-round study, so Test† results below are exploratory. The new tests and aggregation choices were made after seeing the results.

## 1. What does the original experiment establish?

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

## 2. Seven two-round comparisons

Entries show **LLM → Num minus Num → LLM** in pp with pointwise 95% crossed intervals. Each adjusted $p$ uses [Holm’s procedure](https://www.jstor.org/stable/4615733) on the seven exact two-sided seed tests for that split. Bootstrap intervals and exact tests answer different questions.

| Classifier and editor | Seeds | Dev effect [95% interval] | Dev adjusted $p$ | Test† effect [95% interval] | Test† adjusted $p$ |
|---|---:|---:|---:|---:|---:|
| R1 Gemini | 5 | +2.06 [0.30, 3.90] | .281 | +1.49 [0.07, 3.06] | .375 |
| R2 Claude | 5 | +1.74 [0.07, 3.81] | .281 | +1.30 [−0.02, 2.92] | .625 |
| R2 Gemini | 3 | +1.76 [−0.54, 4.01] | .281 | +1.67 [0.04, 3.44] | .703 |
| R3 Gemini | 8 | +1.79 [−0.46, 4.06] | .281 | +2.09 [0.65, 3.55] | .055 |
| R3 Astra | 8 | +0.80 [−0.77, 2.48] | .281 | +0.36 [−0.81, 1.61] | .703 |
| R4 Gemini | 8 | +2.08 [−0.11, 4.34] | .219 | +1.46 [−0.69, 3.59] | .625 |
| R4 Astra | 8 | +1.19 [−0.89, 3.21] | .281 | +0.44 [−1.04, 1.94] | .703 |

![Paired differences by development seed with crossed intervals and adjusted p-values](figures/paper_order.png)

**Resolution of the test.** With $m$ nonzero paired differences, the smallest possible two-sided sign-flip probability is $2^{1-m}$. The smallest $p$ among seven hypotheses must be at most $0.05/7=0.00714$ to start Holm rejection. Eight unanimous pairs yield $0.0078125$. Nine nonzero pairs would make a first rejection possible. This is a mathematical minimum, not a sample-size recommendation. A future study should plan power for a scientifically meaningful effect before collecting fresh data.

**Sensitivity to test choice.** On development, the alternative paired $t$ tests would identify R1 Gemini after Holm correction ($p=0.0124$). The sentence-only tests identify no development comparison after Holm correction. Neither alternative replaces the original paired sign-flip criterion. On both splits every row’s mean remains positive when any single seed is omitted.

## 3. How much evidence is there across the runs?

The average gives each observed classifier–editor combination equal weight. A seed repeated across configurations is one block. For cohort $c$ with $n_c$ seeds and order effect $D_{cs}$ in pp, the statistic for a panel of $C$ cohorts is

$$
\widehat{D} = \sum_s b_s, \qquad b_s = \sum_{c:\,s\in c}\frac{D_{cs}}{C n_c}.
$$

We enumerate one common sign per seed ID, preserving dependence across all its rows. For the seven-row panel, this yields $2^{11}$ assignments. The test assumes independent blocks whose joint contrasts are symmetric about zero under the null, conditional on the given sentences. That is a stronger null than a zero average allowing offsetting nonzero effects. A rejection cannot establish a benefit in every setting or extrapolate to new architectures.

For the paired bootstrap, the seven-row design resamples seed IDs within the three groups sharing the same coverage (0–4, 5–7 and 100–102). One common sentence draw serves all rows in a split. The matched R3/R4 panel resamples all eight IDs as a single group. These intervals condition on the included classifiers and editors.

| Panel | Dev effect [95% interval] | Test† effect [95% interval] | Raw block $p$, dev / Test† | Holm over 27, dev / Test† |
|---|---:|---:|---:|---:|
| All seven | +1.63 [0.46, 2.86] | +1.26 [0.37, 2.20] | .00098 / .00098 | .0264 / .0264 |
| Omit R2 Gemini pilot | +1.61 [0.49, 2.81] | +1.19 [0.32, 2.12] | .00781 / .00781 | .1484 / .1484 |
| R3 and R4, Gemini and Astra | +1.47 [0.17, 2.82] | +1.09 [0.14, 2.09] | .00781 / .01563 | .1484 / .1484 |

**Influence.** Omitting each cohort in turn leaves a mean advantage of 1.56–1.77 pp on development and 1.12–1.41 on Test†. Omitting one seed ID everywhere it occurs gives 1.49–1.79 and 1.15–1.43 pp. The effect size changes little when the three pilot seeds are excluded, but the number of independent sign assignments falls from 2,048 to 256.

**Multiplicity.** For each of the three panels we evaluated four final contrasts on two splits plus the step-100 development contrast, giving 27 tests. When we also include those nine contrasts for each of the seven individual rows, the family contains 90 tests. The all-seven ordering result has adjusted $p=0.0264$ for the 27 and $p=0.0879$ for the 90. Both are retrospective sensitivity checks. Neither correction turns the reused test set into independent validation. Direct editor comparisons and the frozen hypotheses are reported separately.

## 4. Which stage helps?

| Equal-weight mean over seven rows | Dev effect [95% interval], pp | Test† effect [95% interval], pp |
|---|---:|---:|
| Edited start minus random start at step 100 | +15.30 [12.76, 17.79] | Unmeasured |
| LLM → Num minus Num at step 1,000 | +2.00 [0.58, 3.47] | +1.78 [0.72, 2.89] |
| Num → LLM minus Num | +0.37 [−0.45, 1.19] | +0.52 [−0.07, 1.11] |
| LLM → Num minus LLM alone | +2.27 [0.65, 4.00] | +1.65 [0.46, 2.89] |

- **Initial accuracy and learning rate.** The step-100 advantage over a random start has a positive pointwise interval in all seven rows. In the original Claude experiment, the gap was already 13.07 pp at step zero, 12.22 pp at step 100 and 0.87 pp at step 1,000. The change through step 100 was −0.85 pp ($p=1$). The normalized trapezoidal area between the accuracy curves was +3.59 pp ($p=0.0625$). The early advantage reflects a useful starting classifier. Faster early learning is unestablished.
- **Repair.** Frozen Claude late edits improved feedback accuracy by 5.94 pp and changed test accuracy by −0.02 pp [−0.99, 0.92]. Across the two-round development rows, removing R4 changes the mean late-edit gain from +0.37 to −0.06 pp. R4 Astra is the clearest exception, with +1.69 pp [0.09, 3.33] on development and +1.98 [0.70, 3.32] on Test†. These pointwise gains do not clear the seven-test seed correction.
- **Retention.** In frozen Claude runs, reducing the learning rate to 1% of baseline preserved 12.67 pp more initially correct predictions, while reducing overall accuracy by 3.32 pp. Both two-sided exact tests give $p=0.0625$. Retention alone does not measure how many errors training fixes.
- **Editor comparisons.** R3 and R4 share starting checkpoints across Gemini and Astra. Astra gained 1.83 pp less than Gemini from subsequent training on R3 [−4.76, 1.02] and 2.31 pp less on R4 [−4.20, −0.29] on development. We adjusted the 22 two-round comparisons across two rungs, five final contrasts on both splits and one step-100 contrast per rung. The smallest adjusted $p$ was 0.172. There is no reliable ranking of the two editors from these tests.

## 5. Audit trail

The [prediction audit](results/report_inference/crossed_audit.csv) matched 499 of 500 correct counts. Gemini R3, seed 3, two rounds followed by AdamW had 1,248 correct Test† predictions on replay versus 1,249 archived. We report archived accuracy and seed tests alongside replay-based sentence intervals. This changes the corresponding row mean by less than 0.007 pp. All 27 panel sign-flip probabilities were unchanged. The entire original Claude comparison reproduced exactly.

- [Individual effects, exact tests, sensitivity tests and leave-one-out ranges](results/report_inference/individual.csv)
- [Crossed and single-source intervals](results/report_inference/crossed.csv), [editor comparisons](results/report_inference/editor_comparisons.csv) and [frozen hypotheses](results/report_inference/hypotheses.csv)
- [Aggregate effects and both adjustment scopes](results/report_inference/panel.csv), [seed contributions](results/report_inference/block_contributions.csv) and [omissions](results/report_inference/omit_one.csv)

All reported effects above are percentage points. The raw crossed and editor-comparison files store accuracy proportions. Columns ending in `_pp` are already in percentage points. A constant paired difference makes a Student $t$ statistic undefined for one secondary pilot contrast. That entry is blank and its slot is retained in the correction. See [the lab notebook](LAB_NOTEBOOK.md) for offline reproduction commands.
