# Custom project: When Should a Language Model Edit a Sentiment Classifier’s Weights?

Angelina Li · Misha Zhernevskii

Johns Hopkins University

## Abstract

A large language model (LLM) can assign weights to sentiment-bearing words before a classifier sees a minibatch. Can it also improve a classifier that has already learned from labels? We compare both orders of direct weight editing and AdamW on binary Stanford Sentiment Treebank classification. In a five-seed experiment with Claude and a one-hidden-layer network, editing first achieved 66.24% test accuracy, compared with 65.21% for editing last and 65.23% for AdamW alone. The advantage over editing last was positive for every seed, but the two-sided exact test gave $p=0.0625$. Across seven exploratory classifier–editor combinations spanning Claude, Gemini and GPT-6.2 Astra, editing first led by 1.63 percentage points on average after two rounds on development data. No individual ordering effect survived multiplicity correction. The clearest advantage was already present early in training, and subsequent optimization sometimes erased an editor’s initial lead.

## 1 Introduction

The word *compelling* never occurs in our 128 feedback sentences. Yet in its first edit to a randomly initialized linear classifier, Gemini increased the coefficient for *compelling* in the positive log odds from 0.06 to 2.80. A single proposal can assign sentiment to many such words. Editing after supervised training carries a different risk. Changing a weight to fix a visible error may overturn correct predictions elsewhere. When should an editor intervene?

We study this question by giving an editor access to a small network’s parameters, named inputs and errors on a fixed training subset. The editor proposes numerical changes. We compare applying these changes before supervised training, applying them afterward, and running each procedure alone. The editor stays fixed throughout. Only the sentiment classifier changes.

Two questions motivate the design. If an edited initialization improves early accuracy, does that advantage persist after the same number of gradient steps? If editing a trained classifier lowers loss on the feedback examples, does it correct more unseen predictions than it breaks? We separate these questions by tracking learning curves, counting prediction changes and perturbing the link between input names and weights. The distinction matters for deployment. If a short sequence of edits already yields a competent model, the cost of another training stage needs a separate justification.

Our original experiment fixed the comparison on a single multilayer perceptron before we evaluated the test set. Our follow-up analysis compares seven combinations of classifier and editor at a common round limit. Across these experiments, the initial advantage of one editor over another did not always persist through supervised training.

<!-- page -->

## 2 Related work

**Writing and editing parameters.** Takehi et al. [1] demonstrate that language models can read numerical tensors, construct small policies and repair existing networks. Lehmann [2] finds that policy optimization can undo behavior written into game agents. Our setting replaces reinforcement learning with supervised sentiment classification. This lets us identify precisely which examples change label after each stage and measure whether training preserves correct decisions.

**Feedback as an optimization signal.** OPRO [3] prompts an LLM with previous solutions and scores to propose a better candidate. Here the candidate is a patch to the current network, and an external evaluator decides whether to keep it. MEND [4] instead learns an auxiliary network that transforms gradients to perform targeted model edits. Our editor receives no gradients or task-specific fine-tuning. It may alter any classifier weight, and we evaluate the resulting decision rule on the full split. This makes collateral errors as important as corrections.

**Lexical evidence.** Wang and Manning [5] show that simple word and bigram features provide strong sentiment baselines. Their use of class-specific count ratios motivates a diagnostic here. If the editor exploits feature names, the signed weights it writes should correlate with empirical word polarity even for features missing from its feedback set.

## 3 Task and classifiers

**Data.** We use complete sentences from the original Stanford Sentiment Treebank (SST) [6], preserving its splits. We map root labels 0 and 1 to negative, 3 and 4 to positive, and discard neutral roots. Of 6,920 eligible training sentences, we draw a stratified pool of 2,048 (1,068 positive) and a stratified feedback subset of 128 (67 positive) with data seed 0. AdamW trains on the entire pool, including the feedback subset. Development and test comprise 872 and 1,821 sentences, respectively. The majority class accounts for 50.9% of development examples and 50.1% of test examples.

**Representations.** We lowercase tree leaves and drop punctuation and English stop words while retaining negators. Rungs R1–R3 use 256 features ranked by training-pool document frequency, with negators retained if they occur in at least two documents. We fit smoothed inverse document frequencies on this pool and normalize each nonzero TF–IDF vector to unit length. The vocabulary contains 248 unigrams and eight bigrams. For 60 of 872 development sentences, every feature is zero. R1–R3 must give all 60 the same prediction.

**Table 1.** Classifiers in order of parameter count, including biases. Each outputs two logits. $\eta$ is the AdamW learning rate and $\lambda$ the decoupled weight decay.

| Rung | Classifier | Parameters | $\eta$ | $\lambda$ |
|---|---|---:|---:|---:|
| R1 | Linear softmax regression | 514 | 0.0010 | 0 |
| R2 | ReLU multilayer perceptron (MLP), width 16 | 4,146 | 0.0003 | 0.01 |
| R3 | ReLU MLP, two hidden layers of width 16 | 4,418 | 0.0003 | 0.01 |
| R4 | Single-head self-attention, width 8 | 5,538 | 0.0003 | 0 |

R4 preserves the order of up to 24 filtered tokens. Its vocabulary expands the 248 unigrams to 640 words plus an unknown token. It adds learned position vectors to word embeddings, applies scaled dot-product self-attention with a residual connection, and averages over nonpadding positions. A bias, ReLU and linear map produce the logits. R4 changes both vocabulary and architecture, which precludes attributing an accuracy difference between rungs to attention alone.

**Why these sizes?** Each network fits in a single editor prompt with all tensor values visible. R1 also gives a directly interpretable coefficient. For binary softmax regression, $W_{1j}-W_{0j}$ is the contribution of a unit of feature $j$ to the positive log odds. In the opening example (Gemini, seed 0), the same patch set this coefficient to $-2.80$ for *boring* and reduced mean feedback cross-entropy (CE) from 0.695 to 0.596 nats. A change in a hidden layer has no equally simple interpretation.

<!-- page -->

## 4 Experimental design

### 4.1 Two update procedures

Let $\theta_s$ denote a random initialization for seed $s$. Numerical training $N_G$ minimizes CE with AdamW [7] for $G=1{,}000$ updates with batches of 64. Each run starts with fresh optimizer state and uses the same minibatch order for a given seed. Development sweeps set the hyperparameters in Table 1. For R2 the pilot considered three learning rates and two weight decays. Similar development accuracies led us to select the learning rate by CE.

The editing procedure $T_K$ requests one proposal in each of $K$ stateless rounds. Each prompt gives the task, architecture, named features, weights rounded to three decimal places, previous round summaries, feedback CE and accuracy, and up to 16 highest-loss misclassified feedback examples. The editor proposes one patch that sets, adds to or scales selected tensor entries. The evaluator applies valid patches to full-precision parameters and accepts only a strict decrease in feedback CE. Invalid indices, nonfinite values or magnitudes above 100 invalidate a patch. Invalid and rejected proposals both consume a round. No editor in the main comparison has tools or access to development or test data.

We compare **Num** $N_G(\theta_s)$, **LLM** $T_K(\theta_s)$, **LLM → Num** $N_G(T_K(\theta_s))$ and **Num → LLM** $T_K(N_G(\theta_s))$. Each hybrid reuses its corresponding first stage. Equal $K$ and $G$ match proposal and gradient budgets. Token counts, feedback evaluations and wall time can differ.

### 4.2 Frozen experiment and exploratory extensions

After the pilot we fixed the protocol for R2 at $K=10$, seeds 0–4, with Claude Opus 5.5 (high effort) in place of the originally proposed GPT-6 Astra. Test accuracy is the primary endpoint for this experiment. We evaluate three hypotheses. **H1** predicts an advantage over random initialization at step 100. **H2** predicts a net increase in correct predictions from editing after training. **H3** predicts that smaller learning rates preserve more initially correct decisions at a cost to adaptation.

We subsequently used Gemini 4 Neon and OpenAI GPT-6.2 Astra (both medium effort). We compare the first two rounds across all available rungs because post-training trajectories for these editors stop at two rounds. Initial trajectories have three rounds. Prompts state the planned horizon, so prefixes can differ from independent two-round runs. We treat all prefix and extension results as exploratory, including reuse of the same test sentences (marked Test†). The first prompts and starting checkpoints match byte for byte between Gemini and Astra on R3 and R4. R2 Gemini uses pilot seeds 100–102, precluding a paired comparison with the frozen Claude run.

### 4.3 Paired evaluation

We report accuracy in percent and paired differences in percentage points (pp). For split $S$, let $A_S$ be the fraction correct. Define a positive effect to favor editing first, reversing the sign of the proposal’s $\Delta_s$ for ease of interpretation.

$$
D_s = 100\left[A_S(N_G(T_K(\theta_s))) - A_S(T_K(N_G(\theta_s)))\right].
$$

We compute means and sample standard deviations (SDs) across seeds. To respect the paired design [8], we enumerate all $2^n$ sign assignments to the $n$ seed differences and compare absolute mean differences. This two-sided test assumes independent, sign-symmetric differences under the null. Unadjusted Student $t$ intervals summarize uncertainty over seeds conditional on the fixed examples. They rely on approximate normality and can disagree with discrete tests at small $n$.

**Replay audit.** We reconstructed results from the archived editing trajectories, replaying AdamW on CPU. Of 870 accuracy checks across splits, checkpoints and budgets, 867 agreed exactly in correct counts. Three checks on two Gemini R3 runs differed by one correct prediction each. We retain the archived final scores and use the same replay code for both step-100 measurements. We count the first five Astra seeds only once in the expanded eight-seed runs.

<!-- page -->

## 5 Does the order matter?

### 5.1 Frozen five-seed experiment

**Table 2.** R2, Claude, ten editing rounds. Test means and seed SDs. Macro-F1 averages the two class F1 scores and is reported in percent. Lower CE is better.

| Method | Accuracy (%) | Macro-F1 (%) | CE (nats) |
|---|---:|---:|---:|
| Num | 65.23 ± 0.19 | 65.10 ± 0.19 | 0.6056 ± 0.0011 |
| LLM | 62.61 ± 1.37 | 62.14 ± 1.31 | 0.6265 ± 0.0115 |
| LLM → Num | **66.24 ± 0.32** | **66.12 ± 0.33** | **0.5929 ± 0.0035** |
| Num → LLM | 65.21 ± 0.46 | 65.01 ± 0.48 | 0.6075 ± 0.0060 |

Editing first led by 1.03 pp over editing last (95% $t$ interval [0.70, 1.37]) and by 1.01 pp over Num [0.56, 1.46]. The five order differences were +1.26, +0.82, +0.77, +1.37 and +0.93 pp in seed order. Both comparisons attained the smallest possible two-sided sign-flip $p$ for five seeds, 0.0625.

![Learning curves from edited and random starts and feedback versus test accuracy during late editing](figures/paper_frozen.png)

**Figure 1.** Frozen Claude study. Lines show five-seed means and shading shows one SD. (a) Accuracy from the edited start is already 65.00% at step 100 versus 52.78% from random initialization. (b) Late editing improves feedback accuracy while test accuracy stays near 65%.

**What is sampled matters.** Holding the test set fixed, a paired $t$ test gives $p=0.0010$. Its normality assumption is hard to assess with five seeds. Conversely, holding the five fitted pairs fixed and flipping the sign of each sentence’s summed difference gives $p=0.0442$ under independent sentence-level sign symmetry. This asks about the fitted classifiers on other sentences. Neither conditional test accounts for both sources of variation.

We therefore drew 50,000 paired bootstrap samples [9], independently resampling five seeds and 1,821 sentences with replacement and using their Cartesian product for all methods. The 95% percentile interval for order was [0.82, 1.24] pp resampling seeds alone, [0.03, 2.02] resampling sentences alone and [−0.08, 2.13] resampling both. The corresponding joint interval versus Num was [−0.08, 2.10]. The wider intervals temper the evidence for a gain on new seeds and sentences. All intervals are pointwise.

**Compute and selection controls.** A thousand AdamW steps on R2 took about 0.07 seconds on the original CPU, compared with about 181 seconds for ten editor calls. Extending Num under that time budget reached the 50,000-step cap on every seed. Test accuracy declined to 62.66% and CE rose to 1.3332 nats. This control shows the cost of prolonged training at a fixed rate. It cannot rule out a better stopping rule.

In a separate exploratory control, we trained 50 random starts (seeds 1,000–1,049) per architecture. On R2, the mean development accuracy was 66.95% (SD 0.42 pp). Selecting the lowest feedback CE among all 50 yielded 67.43%, compared with 67.66% averaged over the five edited starts. The selected model scored 64.91% on Test†. This control puts the improvement over random starts in context, though it does not equate the cost of generating the candidate models.

<!-- page -->

### 5.2 Two-round comparisons across four rungs

**Table 3.** Exploratory mean accuracy (%) at $K=2$. Each cell gives development / Test†. R1 and Claude R2 use seeds 0–4, Gemini R2 uses 100–102, and R3 and R4 use 0–7. The repeated Num entries for R3 and R4 are shared baselines. Astra denotes GPT-6.2 Astra.

| Rung | Editor | $n$ | Num | LLM | LLM → Num | Num → LLM |
|---|---|---:|---:|---:|---:|---:|
| R1 | Gemini | 5 | 67.43 / 65.58 | 67.94 / 66.29 | 69.24 / 67.04 | 67.18 / 65.55 |
| R2 | Claude | 5 | 66.79 / 65.23 | 60.96 / 60.42 | 68.19 / 66.84 | 66.44 / 65.55 |
| R2 | Gemini | 3 | 67.16 / 64.98 | 66.97 / 65.20 | 68.96 / 66.81 | 67.20 / 65.15 |
| R3 | Gemini | 8 | 67.03 / 64.98 | 66.50 / 65.79 | 68.97 / 67.28 | 67.17 / 65.18 |
| R3 | Astra | 8 | 67.03 / 64.98 | 67.32 / 66.69 | 67.95 / 65.66 | 67.14 / 65.30 |
| R4 | Gemini | 8 | 68.02 / 67.63 | 68.99 / 67.52 | 71.29 / 69.77 | 69.21 / 68.31 |
| R4 | Astra | 8 | 68.02 / 67.63 | 70.91 / 69.96 | 70.90 / 70.06 | 69.71 / 69.62 |

Editing first outperformed editing last on average in every row, by 0.80–2.08 pp on development and 0.36–2.09 pp on Test†. The largest development advantage occurred with Gemini on R4. The smallest occurred with Astra on R3, where the standalone editor also outperformed both hybrids on Test†. Order alone therefore does not establish that the second stage helps.

![Seven rows of paired development accuracy differences with individual seeds, means and confidence intervals](figures/paper_order.png)

**Figure 2.** Dots give paired seed differences. Diamonds and lines show means and pointwise 95% bootstrap intervals resampling seeds and sentences. Wins count $D_s>0$. Holm adjustment [10] covers seven two-sided development order tests over seeds.

Unadjusted $p$ values ranged from 0.031 to 0.250. Even eight unanimous nonzero differences give a minimum two-sided $p=2/2^8=0.00781$, above Holm’s first cutoff of $0.05/7=0.00714$. The design could not establish individual significance under this rule. All seven means stayed positive when any one seed was removed from each row.

**Exploratory average.** We weighted the seven means equally and gave contributions sharing a seed ID one common sign. Under independent, jointly sign-symmetric seed blocks, all 11 blocks favored editing first on both splits ($p=0.00098$ each). For intervals we resampled IDs within groups with the same coverage and shared each sentence draw across all rows. The mean was +1.63 pp on development [0.46, 2.86] and +1.26 pp on Test† [0.37, 2.20].

Holm adjustment gave $p=0.026$ across 27 retrospective aggregate tests (three panels, four contrasts per split plus early accuracy on development). Including 63 corresponding individual tests gave $p=0.088$. The panels use all rows, exclude the pilot, or restrict to matched R3/R4 runs. This sensitivity and the post hoc grouping limit the claim to evidence of a common tendency.

<!-- page -->

## 6 What does training add to an edited classifier?

### 6.1 Early accuracy and subsequent adaptation

In the frozen study, edited weights led by 13.07 pp before AdamW, 12.22 pp at step 100 and 0.87 pp at step 1,000. The change in the gap through step 100 was −0.85 pp ($p=1.00$). Trapezoidal integration over recorded checkpoints, divided by 1,000 steps, gave a mean advantage of 3.59 pp ($p=0.0625$). H1 describes a favorable starting point. The first 100 steps provide little evidence of faster learning.

![Individual Gemini and Astra development trajectories on the deep MLP and attention classifier](figures/paper_continuation.png)

**Figure 3.** Development accuracy after two edits and at 100 and 1,000 AdamW steps. Thin paths show individual seeds and thick paths show means. Horizontal spacing is categorical. The dashed line shows the final random-start baseline for each classifier.

At two rounds, the seven development gains over random starts ranged from 5.99 to 20.15 pp at step 100 and from 0.92 to 3.27 pp at step 1,000. On R3, Astra began 0.82 pp ahead of Gemini and finished 1.02 pp behind. On R4, a 1.92 pp initial lead became a 0.39 pp deficit. The paired difference in training gains (Astra minus Gemini) was −1.83 pp on R3 (crossed 95% interval [−4.76, 1.02]) and −2.31 pp on R4 [−4.20, −0.29]. No comparison survived Holm correction across 22 paired editor tests (minimum adjusted $p=0.172$).

On Test†, training after Astra reduced R3 accuracy by 1.04 pp and changed R4 by +0.10 pp. After Gemini it added 1.48 and 2.24 pp, respectively. These findings are conditional on the chosen schedule.

### 6.2 Learning rate and editing budget

**Retention (H3).** Among test sentences Claude classified correctly after editing, 85.4%, 94.6% and 98.0% remained correct after training with learning-rate multipliers 1, 0.1 and 0.01, respectively. Test accuracy fell from 66.24% to 64.15% and 62.92%. The smallest rate retained 12.67 pp more correct predictions than the full rate but lost 3.32 pp overall (each two-sided $p=0.0625$).

**A third edit.** For R4, allowing one additional initial proposal raised LLM → Num development / Test† accuracy to 71.89 / 70.11 for Gemini and 71.72 / 71.28 for Astra. On R3 both editors lost 0.16 pp on development. With only two post-training rounds available, these measurements cannot establish a three-round ordering effect.

**Fewer training examples.** Limiting AdamW to the 128 feedback sentences while retaining the original vocabulary enlarged the two-round Gemini advantage over Num to 9.22 pp on R1, 7.76 on R2, 6.54 on R3 and 7.57 on R4 (development). With 1,000 steps fixed, the smaller sample receives many more passes. The experiment confounds the amount of labeled data with repeated exposure to each example.

<!-- page -->

## 7 What changes when the editor intervenes?

### 7.1 Feature identity and the initial decision rule

For each of the 45 two-round initial checkpoints we drew 50 permutations of feature identities. We jointly permuted input columns in R1–R3 or word-embedding rows in R4, keeping the unknown token fixed. This preserves the weights and their norms while breaking their correspondence to words. We scored the resulting classifiers on development data without further training, averaging permutations within each seed first.

**Table 4.** Two-round diagnostics on development data. Intact and shuffled give standalone accuracy (%). Drop gives intact minus shuffled accuracy (pp, mean ± seed SD) before training and after 1,000 steps. The last two columns compare late editing against Num in pp and nats.

| Rung | Editor | Intact | Shuffled | Drop, step 0 | Drop, step 1,000 | $\Delta$Acc | $\Delta$CE |
|---|---|---:|---:|---:|---:|---:|---:|
| R1 | Gemini | 67.94 | 50.49 | 17.44 ± 0.40 | 10.33 ± 1.51 | −0.25 | −0.0332 |
| R2 | Claude | 60.96 | 49.54 | 11.42 ± 6.58 | 2.03 ± 1.47 | −0.34 | +0.0006 |
| R2 | Gemini | 66.97 | 50.12 | 16.86 ± 1.34 | 13.56 ± 4.15 | +0.04 | −0.0080 |
| R3 | Gemini | 66.50 | 49.91 | 16.59 ± 0.79 | 9.53 ± 3.18 | +0.14 | −0.0098 |
| R3 | Astra | 67.32 | 50.44 | 16.88 ± 0.88 | 0.87 ± 0.54 | +0.11 | −0.0160 |
| R4 | Gemini | 68.99 | 50.76 | 18.23 ± 0.80 | 10.33 ± 5.48 | +1.19 | −0.0272 |
| R4 | Astra | 70.91 | 50.64 | 20.27 ± 0.75 | 17.32 ± 1.73 | +1.69 | −0.0240 |

In 44 of 45 cases the original checkpoint beat all 50 permutations. The exception, Claude R2 seed 3, retained its random initialization after an invalid proposal and a rejection. The intervention establishes dependence on feature assignment. By itself it cannot distinguish prior knowledge from feedback.

**Can training recover?** We trained the first five permutations per checkpoint with the same minibatches as their intact counterparts (225 continuations). Astra on R3 recovered to 67.08%, close to the 67.03% random-start baseline. On R4, shuffled Astra weights reached only 53.58% versus 68.02% from random initialization. For R4, a large gap between intact and shuffled models therefore reflects both the benefit of alignment and the difficulty of unlearning a bad assignment.

**Words absent from feedback.** For R1, 101 of 256 features were absent from all 128 feedback sentences. On the other 1,920 training sentences, we estimated each feature’s polarity as the log ratio of its document frequencies conditional on positive versus negative labels, using $(c+1)/(n+2)$ for $c$ occurrences in $n$ class documents. Across the 101 features, Spearman’s correlation with the logit coefficient averaged $-0.046$ at initialization and $0.655$ after two Gemini edits (seed SDs 0.098 and 0.012). The editor could see the feature names. These associations are consistent with lexical knowledge extending beyond the visible errors.

### 7.2 Corrections and collateral errors

**Late editing (H2).** In the frozen study, Claude corrected 44 feedback predictions and broke six (+5.94 pp). On test, it corrected 227 and broke 229 (−0.02 pp, crossed 95% interval [−0.99, 0.92], $p=1.00$). Each sentence contributes once per seed. Ten Gaussian proposals on 1% of parameters under the same acceptance rule ($\sigma=1$ selected in the pilot) yielded 65.06% test accuracy after Num, close to Claude’s 65.21%.

Late edits reduced development CE in six of seven classifier–editor pairs at two rounds. Across R1–R3, accuracy moved by at most 0.34 pp. A change in predicted probability can lower CE without changing the predicted class. R4 behaved differently. Astra increased development accuracy on all eight seeds, correcting 421 predictions while breaking 303. Its Test† gain over Num was 1.98 pp, compared with 0.68 pp for Gemini. Thus repair depends on the setting even though the feedback rule is identical.

<!-- page -->

### 7.3 Does the attention classifier use contextual weighting?

We replaced learned attention probabilities at inference with uniform weights over nonpadding tokens, preserving the value projection, residual and classifier. For R4 after two initial edits and AdamW, we measured accuracy with learned attention minus accuracy with uniform attention. We also examined sentences containing one of 12 negation cues such as *not*, *never* or *without*. This lexical filter includes cases where negation does not reverse sentiment.

**Table 5.** R4 sensitivity to uniform attention, in pp (mean ± SD over eight paired seeds). Positive entries favor learned attention. Parentheses give sentence counts.

| Start | Dev (872) | With cue (200) | Test† (1,821) | With cue (371) |
|---|---:|---:|---:|---:|
| Random | +0.43 ± 0.50 | +0.56 ± 0.50 | +0.23 ± 0.22 | −0.13 ± 0.78 |
| Gemini | +1.18 ± 1.50 | +3.06 ± 2.53 | +0.47 ± 1.30 | +0.77 ± 3.74 |
| Astra | +0.01 ± 0.51 | −0.06 ± 1.08 | −0.43 ± 0.47 | −1.28 ± 0.92 |

Gemini’s apparent dependence on attention in the development subset weakened on Test†. Astra’s accuracy hardly changed on development, and uniform weighting improved its Test† mean. During late editing, neither editor changed the trained query, key or value matrices by more than $10^{-6}$ per entry. Both changed embeddings and output weights on every seed. Changing embeddings can itself alter attention. These observations do not identify a mechanism for reasoning about negation scope.

## 8 Discussion and limitations

**Budget and failures.** Of 90 initial proposals at $K=2$, 74 were accepted, two rejected and 14 invalid. Of 90 late proposals, 86 were accepted, three rejected and one invalid. Seven of eight Astra R4 seeds had one invalid initial proposal. Each referenced a nonexistent vocabulary entry, such as *superb*. Excluding affected runs would leave just one seed. Constraining the editor to valid indices would test whether indexing errors limit its gains. Estimated editor charges for the first two rounds in Table 3, including the Gemini pilot, totaled USD 27.42 for initial edits and USD 28.08 for late edits. An early advantage measured in gradient steps thus comes with inference costs and repeated label access.

**Scope.** All runs share one training pool, one feedback sample and one domain. Seeds vary initialization and minibatch order, with a single stochastic editing trajectory per starting state. We cannot separate editor variability from training variability or rule out prior exposure to SST. Repeated development comparisons and exploratory test reuse further limit generalization.

**Implementation.** We implemented the editing loop and interventions, using PyTorch and scikit-learn for modeling and features [11], scientific Python libraries for analysis and figures [12], and the vendors’ command-line and API clients for inference [13].

## 9 Conclusion and future work

Editing first improved early accuracy across the observed settings. Evidence for a persistent advantage is sensitive to the unit of inference and multiplicity correction. Late editing helped most on R4. A follow-up should fix a balanced panel of editors and classifiers before testing, use independent training samples, repeat calls at fixed initializations and compare against a sentiment lexicon.

## Contributions

**Angelina Li** directed the eight-seed Astra replication and cross-editor analysis. **Misha Zhernevskii** contributed the training and editing code, Claude and Gemini experiments, controls and initial report. OpenAI Codex assisted with implementation, analysis, verification and drafting.

<!-- page -->

## References

[1] Rikiya Takehi, Jayden Teoh, Alex Zhang and Omar Khattab. 2026. [Sparks of Weight-Space Programming: LLMs Can Natively Read & Write Neural Network Weights](https://rikiyat.github.io/blog/weight-space-programming/). MIT CSAIL research blog, 2 November.

[2] Jens Lehmann. 2026. [Compiling Known Rules into Compact Neural Agents: Weight-Space Programming on Unseen Games](https://arxiv.org/abs/2611.16981). arXiv preprint 2611.16981.

[3] Chengrun Yang, Xuezhi Wang, Yifeng Lu, Hanxiao Liu, Quoc V. Le, Denny Zhou and Xinyun Chen. 2024. [Large Language Models as Optimizers](https://arxiv.org/abs/2309.03409). International Conference on Learning Representations.

[4] Eric Mitchell, Charles Lin, Antoine Bosselut, Chelsea Finn and Christopher D. Manning. 2022. [Fast Model Editing at Scale](https://arxiv.org/abs/2110.11309). International Conference on Learning Representations.

[5] Sida Wang and Christopher Manning. 2012. [Baselines and Bigrams: Simple, Good Sentiment and Topic Classification](https://aclanthology.org/P12-2018/). Proceedings of ACL, 90–94.

[6] Richard Socher, Alex Perelygin, Jean Wu, Jason Chuang, Christopher D. Manning, Andrew Ng and Christopher Potts. 2013. [Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank](https://aclanthology.org/D13-1170/). Proceedings of EMNLP, 1631–1642. Data from the [Stanford SST mirror](https://huggingface.co/datasets/stanfordnlp/sst), PTB configuration.

[7] Ilya Loshchilov and Frank Hutter. 2019. [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). International Conference on Learning Representations.

[8] Rotem Dror, Gili Baumer, Segev Shlomov and Roi Reichart. 2018. [The Hitchhiker’s Guide to Testing Statistical Significance in Natural Language Processing](https://aclanthology.org/P18-1128/). Proceedings of ACL, 1383–1392.

[9] Art B. Owen. 2007. [The Pigeonhole Bootstrap](https://doi.org/10.1214/07-AOAS122). The Annals of Applied Statistics, 1(2), 386–411.

[10] Sture Holm. 1979. [A Simple Sequentially Rejective Multiple Test Procedure](https://www.jstor.org/stable/4615733). Scandinavian Journal of Statistics, 6(2), 65–70.

[11] Modeling software. [PyTorch](https://pytorch.org/) (network layers, automatic differentiation and AdamW) and [scikit-learn](https://scikit-learn.org/) (English stop words and TF–IDF vectorization).

[12] Analysis software. [NumPy](https://numpy.org/) for arrays and randomization, [pandas](https://pandas.pydata.org/) for aggregation, [SciPy](https://scipy.org/) for statistical calculations and [Matplotlib](https://matplotlib.org/) for plots.

[13] Editor software. [Anthropic Claude Code](https://code.claude.com/) (claude-opus-5-5), [Google Gemini API](https://ai.google.dev/) (gemini-4-neon) and [OpenAI Responses API](https://platform.openai.com/docs/api-reference/responses) (gpt-6.2-astra).
