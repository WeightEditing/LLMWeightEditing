# Custom project: When Should a Language Model Edit a Sentiment Classifier’s Weights?

Angelina Li · Misha Zhernevskii

Johns Hopkins University

## Abstract

Can a large language model (LLM) improve on a neural classifier trained from scratch by editing its weights directly? We compare AdamW alone with editing alone, editing before training and editing after training on the Stanford Sentiment Treebank. In exploratory tests with eight paired seeds, the strongest case for combining both stages came from Gemini on a deep multilayer perceptron. Editing before training improved accuracy by 2.29 percentage points over AdamW alone and 2.09 points over reversing the order. On an attention classifier, Astra editing alone improved accuracy by 2.33 points over AdamW. Adding training then changed 14.2% of predictions but raised accuracy by only 0.10 points, as gains on positive reviews offset losses on negative reviews. The gains over AdamW in these two examples survived adjustment across six comparisons per setting but fell short under a broader correction. The experiments identify promising alternatives for small classifiers while leaving their computational cost relative to training alone unresolved.

## 1 Introduction

The word *compelling* never occurs in our 128 feedback sentences. Yet in its first edit to a randomly initialized linear classifier, Gemini increased the coefficient for *compelling* in the positive log odds from 0.06 to 2.80. The same patch set the coefficient for *boring* to $-2.80$. A single edit can therefore give a classifier a useful starting point before it has processed a minibatch.

What should happen next? Training might extend this lexical knowledge to examples the editor mishandles. It could also overwrite correct decisions. Reversing the order gives the editor a trained model to repair, but accepting a patch on the basis of a few visible errors risks damaging predictions elsewhere.

**Does editing improve on training from scratch?** We compare each procedure involving an LLM with the same classifier trained by AdamW from a random initialization. Editing alone could replace gradient updates if the editor can infer useful weights from the feature names and a small feedback set. Editing before or after training could instead improve accuracy at a fixed number of gradient updates. To isolate the effect of order, we compare those two procedures with the same number of editing rounds.

We hypothesize that the value of an edited start depends on which decisions survive training. To test this explanation, we follow individual predictions. When two editors agree on a sentence that a classifier trained from scratch gets wrong, how often does each retain the correct prediction? When both start wrong, how often does training repair the error? These paired comparisons distinguish two ways to improve accuracy that have different implications for the choice of editor.

<!-- page -->

## 2 Related work

**Writing and editing parameters.** Takehi et al. [1] demonstrate that language models can read numerical tensors, construct small policies and repair existing networks. Lehmann [2] finds that policy optimization can undo behavior written into game agents. Our setting replaces reinforcement learning with supervised sentiment classification. This lets us identify precisely which examples change label after each stage and measure whether training preserves correct decisions.

**Feedback as an optimization signal.** OPRO [3] prompts an LLM with previous solutions and scores to propose a better candidate. Here the candidate is a patch to the current network, and an external evaluator decides whether to keep it. MEND [4] instead learns an auxiliary network that transforms gradients to perform targeted model edits. Our editor receives no gradients or task-specific fine-tuning. It may alter any classifier weight, and we evaluate the resulting decision rule on the full split. This makes collateral errors as important as corrections.

**Lexical evidence.** Wang and Manning [5] show that simple word and bigram features provide strong sentiment baselines. Their use of class-specific count ratios motivates a diagnostic here. If the editor exploits feature names, the signed weights it writes should correlate with empirical word polarity even for features missing from its feedback set.

## 3 Task and classifiers

**Data.** We use complete sentences from the original Stanford Sentiment Treebank (SST) [6], preserving its splits. We map root labels 0 and 1 to negative, 3 and 4 to positive, and discard neutral roots. Of 6,920 eligible training sentences, we draw a stratified pool of 2,048 (1,068 positive) and a stratified feedback subset of 128 (67 positive) with data seed 0. In the main comparisons, AdamW trains on the entire pool, including the feedback subset. Development and test comprise 872 and 1,821 sentences, respectively. The majority class accounts for 50.9% of development examples and 50.1% of test examples.

**Representations.** We lowercase tree leaves and drop punctuation and English stop words while retaining negators. Rungs R1–R3 use 256 features ranked by training-pool document frequency, with negators retained if they occur in at least two documents. We fit smoothed inverse document frequencies on this pool and normalize each nonzero TF–IDF vector to unit length. The vocabulary contains 248 unigrams and eight bigrams. For 60 of 872 development sentences, every feature is zero. R1–R3 must give all 60 the same prediction.

**Table 1.** **Four classifiers span linear, multilayer and attention models.** Parameter counts include biases. Each classifier outputs two logits. We give the AdamW learning rate $\eta$ and weight decay $\lambda$.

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

### 4.1 Four ways to obtain a classifier

**Training.** Given weights $\theta_s$ for seed $s$, AdamW [7] minimizes CE for 1,000 updates with batches of 64. We reset optimizer state and match minibatches within seeds. Development sweeps set the hyperparameters in Table 1.

**Editing.** The frozen LLM receives named inputs, weights rounded to three decimals, feedback accuracy and CE, past round summaries and up to 16 high-loss errors. It proposes patches that set, add to or scale weights. We apply them at full precision and keep a patch only if feedback CE falls. Invalid indices, nonfinite values or magnitudes above 100 invalidate a proposal. Every attempt counts. Editors lack tools and access to development or test data.

![Shared initial weights lead to Edit only or Train only. Applying the second stage gives Edit first or Edit last. Teal arrows mark LLM edits and gray arrows AdamW updates.](figures/paper_design.png)

**Figure 1.** **Both orders reuse the same starting weights.** The upper path edits first (LLM → Num). The lower path trains first (Num → LLM). Teal arrows are LLM editing rounds $T_K$ and gray arrows are AdamW updates $N$. Each box marks a classifier we evaluate, labeled with the composition used in the text.

**Train only** is the conventional baseline, $N(\theta_s)$, where $N$ denotes AdamW. With $K$ rounds of editing $T_K$, we compare Edit only, $T_K(\theta_s)$, Edit first, $N(T_K(\theta_s))$, and Edit last, $T_K(N(\theta_s))$. Both hybrids use the baseline’s 2,048 labels and 1,000 updates plus the LLM calls. Edit only skips gradient updates but uses 128 feedback labels and features built from all 2,048 training texts. These comparisons hold the starting weights fixed. Total computation differs.

### 4.2 Matched experiments and original protocol

Gemini 4 Neon and GPT-6.2 Astra (both medium effort) share initial weights, trained baselines and first prompts on R3 and R4 for seeds 0–7. We compare two proposals per order, the largest common budget. Prompts announce three rounds from initialization and two after training, so a prefix may differ from a standalone two-round run. Gemini also uses seeds 0–4 on R1 and pilot seeds 100–102 on R2.

**Original experiment.** We fixed a ten-round Claude Opus 5.5 protocol on R2 before examining test accuracy. Editing first won on all five seeds by a mean of 1.03 percentage points (pp) over editing last ($p=0.0625$, Appendix A). Test† denotes exploratory reuse of those test sentences.

### 4.3 Paired evaluation

We first subtract Train only accuracy from each alternative’s accuracy within seed. For ordering we subtract Edit last from Edit first. The exact two-sided test [8] compares the absolute mean difference with all $2^n$ sign flips of the $n$ paired differences. It assumes independent, sign-symmetric differences under the null, conditional on the sentences. Pointwise 95% intervals use 50,000 paired bootstrap draws [9]. We independently resample seeds and sentences and evaluate both methods on the same Cartesian product.

We apply Holm correction [10] to all six pairs per editor and classifier, then check all twelve pairs per editor. We chose these families and the prediction analyses after seeing results.

**Reproducibility.** Estimates and tests use archived counts. CPU replay supplies predictions for intervals and error analyses. One Gemini R3 count differs by one, shifting the mean by less than 0.007 pp.

<!-- page -->

## 5 When does editing beat training from scratch?

On the deep MLP (R3), Gemini beat Train only on every seed **only when it edited before training**. On the attention classifier (R4), Astra beat Train only on every seed **even without gradient updates**. Comparing the two orders alone would miss this distinction.

**Table 2.** **Five of twelve comparisons favored editing over Train only on every seed.** Mean Test† accuracy (%) over eight paired seeds. Each edited method uses two rounds. Bold marks gains over Train only with Holm-adjusted $p<0.05$ across the six pairs within each row.

| Classifier | Editor | Train only | Edit only | Edit first | Edit last |
|---|---|---:|---:|---:|---:|
| R3 deep MLP | Gemini | 64.98 | 65.79 | **67.28** | 65.18 |
| R3 deep MLP | Astra | 64.98 | **66.69** | 65.66 | 65.30 |
| R4 attention | Gemini | 67.63 | 67.52 | 69.77 | 68.31 |
| R4 attention | Astra | 67.63 | **69.96** | **70.06** | **69.62** |

![Accuracy gains over Train only for all three editing methods. Gemini R3 gains most from editing first. All three Astra R4 gains are near two points. Filled markers won on all eight seeds.](figures/paper_train_only.png)

**Figure 2.** **Astra R4 gains about two points over training from scratch in all three procedures.** Zero marks Train only. Blue diamonds show Gemini and rose circles show Astra. Filled markers correspond to bold entries in Table 2. Lines give pointwise 95% intervals resampling seeds and sentences. Differences use unrounded scores.

### 5.1 Can editing replace gradient updates?

Astra R4 reached 69.96% with editing alone versus 67.63% with AdamW, a gain of 2.33 pp [0.11, 4.54]. Adding AdamW to those edits gained just 0.10 pp [−1.53, 1.68]. The interval still permits meaningful gains or losses. On R3, Astra editing alone also beat Train only on every seed (+1.71 pp), though the interval accounting for sentence variation included zero [−0.47, 3.90]. Neither Gemini classifier showed a reliable gain from editing alone.

### 5.2 When both stages are used, does order matter?

On R3, editing with Gemini before AdamW gained 2.29 pp [0.73, 3.88] over Train only. Editing after AdamW gained just 0.20 pp [−0.71, 1.10]. Editing first also beat editing last by 2.09 pp and editing alone by 1.48 pp, both on every seed. On R4, Gemini’s 2.13 pp gain from editing before training fell short after correction (adjusted $p=0.234$).

With Astra on R4, both orders beat Train only on every seed (+2.42 pp before training and +1.98 pp after). The ordering effect was +0.44 pp (adjusted $p=0.469$). On R3, neither order reliably beat Train only. Training after Astra edits lowered mean accuracy by 1.04 pp relative to editing alone (adjusted $p=0.078$). Section 6 examines which predictions changed.

**Sensitivity to multiple testing.** Only Gemini R3 showed a significant ordering effect within its setting. That comparison, its gain over editing alone and the five bold entries in Table 2 each had exact $p=0.0078$ and adjusted $p=0.0469$. Grouping twelve tests per editor raised each adjusted $p$ to 0.09375. The comparisons are exploratory.

<!-- page -->

## 6 Which decisions does training preserve or repair?

### 6.1 Training preserved more of Gemini’s correct decisions on R3

After Astra edits, training corrected more R3 errors than after Gemini edits (1,619 versus 1,398). It also introduced more errors (1,770 versus 1,183). These counts cover eight evaluations of 1,821 test sentences.

For each seed we selected sentences where the edited classifiers agreed with each other and disagreed with Train only. An accurate prediction after training represents retention if both were initially right and repair if both were initially wrong (Table 3).

**Table 3.** **On R3, Gemini retains more correct predictions and Astra repairs more errors.** Mean Test† accuracy after training across eight seeds, conditional on the shared initial decision. Cases count sentence–seed pairs. The gap is Gemini minus Astra in pp, with a 95% interval resampling seeds and sentences.

| Classifier | Before training | Cases | Gemini (%) | Astra (%) | Gap | 95% interval |
|---|---|---:|---:|---:|---:|---:|
| R3 deep MLP | Both correct | 1,387 | **76.4** | 26.3 | +50.1 | [37.8, 61.9] |
| R3 deep MLP | Both wrong | 1,082 | 31.2 | **79.6** | −48.3 | [−61.1, −34.9] |
| R4 attention | Both correct | 2,060 | 67.7 | 70.5 | −2.7 | [−13.6, 6.8] |
| R4 attention | Both wrong | 1,738 | 49.7 | 44.7 | +5.0 | [−3.8, 15.0] |

On R3, Gemini retained 50.1 pp more shared correct predictions [37.8, 61.9]. Astra repaired 48.3 pp more shared errors [34.9, 61.1]. Both differences held on every seed on both splits. We recomputed conditional rates in each bootstrap draw. These differences were much smaller on R4.

### 6.2 Astra’s gains on positive reviews offset losses on negative reviews

On R4, AdamW changed 2,068 of 14,568 Astra decisions (14.2%). It fixed 1,041 errors and introduced 1,027. The net gain was just 14 correct predictions.

![Every Astra R4 seed gains positive recall and loses negative recall after training. Overall accuracy changes little, while mean ROC AUC rises from 0.776 to 0.785.](figures/paper_recall.png)

**Figure 3.** **Training after Astra edits shifts recall in opposite directions on R4.** Thin lines pair each seed’s Test† scores. Thick lines show means. Positive recall rose by 12.86 pp (**a**), negative recall fell by 12.62 pp (**b**) and accuracy rose by 0.10 pp (**c**). $\Delta$ gives the change in means. The note in **c** gives mean ROC AUC, which rose on every seed.

Each class showed the same shift on every seed on both splits. Test† cross-entropy fell from 0.5663 to 0.5557 nats.

**Could a threshold shift explain the change?** For each seed we set the edited classifier’s threshold to approximate the trained model’s positive prediction rate on development data. This reproduced 1,361 of 2,068 test changes but also flipped 788 other decisions. Training improved mean area under the ROC curve from 0.776 to 0.785, with gains on every seed. A threshold alone cannot change the ranking.

<!-- page -->

## 7 When is an edited start useful?

### 7.1 The editor uses words absent from feedback

On R1, 101 features never appeared in feedback. We estimated their polarity from the other 1,920 training sentences by the log ratio of class-specific document frequencies with add-one smoothing. Across five seeds, the mean Spearman correlation with the positive log-odds coefficient rose from −0.046 to 0.655 after two Gemini rounds.

Permuting word identities reduced Gemini R3 development accuracy from 66.50% to 49.91% (50 permutations per seed). After training on five permutations per seed the deficit was still 9.53 pp. This control cannot distinguish lexical knowledge from prior exposure to SST.

### 7.2 The apparent saving in labels depends on when training stops

From identical Gemini R4 edits, we trained on 128 or 2,048 labels with the same vocabulary from all 2,048 texts. At a fixed number of updates, the smaller sample received sixteen times as many passes.

![Gemini R4 test accuracy falls with 128 labels and rises with 2,048 labels from a common edited start.](figures/paper_labels.png)

**Figure 4.** **With 128 labels, mean accuracy falls below the edited start at every recorded update.** Both curves start at 67.52% (eight seeds). The dotted line marks Train only at 1,000 updates with all labels.

**Table 4.** **Per-seed selection narrows the gap with Train only.** Gemini R4 Test† accuracy (%). We minimized development CE at steps 0, 50, 100, 200, 400, 600 and 1,000 per seed or across seeds for each method.

| Checkpoint rule | Train only, 2,048 | Edit first, 128 | Edit first, 2,048 |
|---|---:|---:|---:|
| Fixed at 1,000 steps | 67.63 | 64.47 | **69.77** |
| Shared across seeds | 67.63 | 66.98 | **69.38** |
| Selected per seed | 67.63 | 67.67 | **70.01** |

With per-seed selection the 128-label model led Train only by 0.03 pp but won just three seeds. With a shared checkpoint it trailed by 0.65 pp. With per-seed selection, expanding the training set from 128 to 2,048 labels improved accuracy on every seed by a mean of 2.34 pp. The near tie cannot establish a sixteenfold saving in labels.

### 7.3 The edited weights retained their direction under AdamW

On R2, the first-layer rows edited by Claude stayed closer to their initial directions under AdamW than under stochastic gradient descent with momentum (mean cosine similarity 0.996 versus 0.554). Gains over training alone were 1.01 and 0.05 pp ($p=0.0625$ for the difference). Learning rates and decay rules also differed (Appendix A).

<!-- page -->

## 8 Discussion and limitations

### 8.1 Does the ordering effect differ between editors?

On R4, switching from Edit last to Edit first helped Gemini more than Astra. Yet Astra reached 70.06% with Edit first, slightly above Gemini’s 69.77%. Gemini’s larger gain reflects its lower Edit last accuracy (68.31% versus 69.62%).

For each seed we subtracted Astra’s ordering effect from Gemini’s. This paired interaction tests whether the editors differ in sensitivity to order. We applied Holm correction across two classifiers and two splits.

**Table 5.** **The largest estimated gap occurs on R3 test sentences.** Editor columns give Edit first minus Edit last in pp. The gap is Gemini minus Astra, computed before rounding. Intervals and adjusted $p$ values refer to the gap.

| Classifier | Split | Gemini | Astra | Gap | 95% interval | Adjusted $p$ |
|---|---|---:|---:|---:|---:|---:|
| R3 deep MLP | Dev | +1.79 | +0.80 | +0.99 | [−1.29, 3.24] | 0.258 |
| R3 deep MLP | Test† | +2.09 | +0.36 | **+1.74** | [0.14, 3.28] | 0.031 |
| R4 attention | Dev | +2.08 | +1.19 | +0.89 | [−1.58, 3.37] | 0.672 |
| R4 attention | Test† | +1.46 | +0.44 | +1.02 | [−1.17, 3.30] | 0.672 |

Only the R3 test interaction survived the four-test adjustment. A broader correction over 22 editor comparisons, including single-stage accuracy and training gains, gave $p=0.172$. Neither development comparison established a difference. These results offer limited support for a general editor ranking.

### 8.2 What the experiment can identify

We used one SST training pool, one feedback subset and one editing trajectory per starting state. Seeds vary initialization and minibatch order. Editor variability and training variability remain confounded. The Gemini R3 and R4 samples grew from five to eight seeds. Fixed-sample tests omit the effect of repeated looks, and reusing test sentences limits independent validation.

On seven of eight R4 seeds, an invalid vocabulary entry cost Astra one initial proposal. We count all attempts to avoid selecting unusually successful runs. We used PyTorch and scikit-learn [11], scientific Python libraries [12] and the vendors’ clients [13].

## 9 Conclusion and future work

For the deep MLP, initializing with Gemini before the same 1,000 AdamW updates improved on training from scratch by 2.29 pp. For the attention classifier, Astra editing alone gained 2.33 pp over that classifier’s baseline. It avoided gradient updates but required a pretrained editor. Establishing a practical cost advantage would require matching total compute or wall time, including editor inference.

A replication should fix the sample size and stopping rule in advance, repeat editor calls at identical weights and evaluate class recall on an independent corpus. Fitting only the output bias would test how much of the recall shift is recoverable at a fixed ranking of sentences.

## Contributions

Both authors conceived the project and jointly designed the experiments, including the full pipeline from data preparation through evaluation. They also analyzed the results and wrote the report together. **Misha Zhernevskii** implemented the experimental pipeline and ran the Claude and Gemini experiments. **Angelina Li** ran the Astra experiments and designed and created the project poster.

We used OpenAI Codex, Claude, and Gemini to assist with implementation, analysis, verification, and drafting.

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

<!-- page -->

## Appendix A. Original Claude experiment on R2

After the pilot, we fixed the architecture, ten editing rounds, five seeds (0–4) and test accuracy as the primary endpoint before examining the test split. Claude Opus 5.5 ran at high effort. We expected an advantage at step 100 (H1), more repairs than new errors after late editing (H2) and better retention at smaller learning rates at the expense of adaptation (H3).

**Table A1.** **Editing first had the highest mean test accuracy on R2.** Entries show means ± one standard deviation over five seeds. Lower cross-entropy (CE) is better.

| Procedure | Accuracy (%) | Macro-F1 (%) | CE (nats) |
|---|---:|---:|---:|
| Edit first | **66.24 ± 0.32** | **66.12 ± 0.33** | **0.5929 ± 0.0035** |
| Train only | 65.23 ± 0.19 | 65.10 ± 0.19 | 0.6056 ± 0.0011 |
| Edit last | 65.21 ± 0.46 | 65.01 ± 0.48 | 0.6075 ± 0.0060 |
| Edit only | 62.61 ± 1.37 | 62.14 ± 1.31 | 0.6265 ± 0.0115 |

Editing first beat editing last on all five seeds by a mean of 1.03 pp. The smallest possible two-sided exact $p$ with five nonzero differences is $2/2^5=0.0625$. The order comparison attained that limit. Resampling seeds alone gave a 95% interval of [0.82, 1.24] pp. Resampling both seeds and sentences widened it to [−0.08, 2.13] pp. The 1.01 pp gain over training alone had a similar joint interval [−0.08, 2.10].

![The development lead of an edited start falls from 13.07 points before AdamW to 0.87 after 1,000 updates.](figures/paper_frozen.png)

**Figure A1.** **Claude’s early advantage was already present before training.** Points show the mean development accuracy of Edit first minus Train only after equal numbers of AdamW updates. Shading spans one standard deviation across five seeds.

**Early accuracy (H1).** At update 100, the edited classifier reached 65.00% development accuracy versus 52.78% from a random start. The lead had been 13.07 pp at step zero. This supports a better initialization, with little evidence of faster learning.

**Late repair (H2).** Claude corrected 44 feedback errors and introduced six across five seeds. On test it corrected 227 and introduced 229. The improvement on feedback examples failed to generalize.

**Learning rate (H3).** Reducing the learning rate to 1% of baseline increased retention of initially correct test predictions from 85.4% to 98.0%, while accuracy fell to 62.92%. Preserving decisions can also preserve errors.

**Optimizer sensitivity.** On every seed Claude edited the two first-layer rows with the largest post-edit norms. After 1,000 updates their mean cosine similarity to the edited rows was 0.996 for AdamW and 0.554 for stochastic gradient descent (SGD) with momentum 0.9. For the other 14 rows, mean cosine similarity was 0.449 and 0.547, respectively. The edited rows’ final-to-initial norm ratios averaged 1.005 and 0.210. Relative to a random start with the same optimizer, editing gained 1.01 pp with AdamW and 0.05 pp with SGD on Test† ($p=0.0625$ for the difference). Learning rates (0.0003 versus 0.03) and decay rules (decoupled versus coupled) differed, preventing attribution to adaptive preconditioning alone.
