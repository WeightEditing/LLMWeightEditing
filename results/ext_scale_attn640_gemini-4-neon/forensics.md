# Mechanistic Forensics: `attn640` (`ext_scale_attn640_gemini-4-neon`, seeds 0–7)

Slice sizes: dev=872, dev negation=200, dev non-negation=672; exploratory test=1821 (neg=371, non-neg=1450).

## (a) Accuracy Across Conditions & Slices (mean ± SD, 5 seeds)

| Condition | Dev overall (n=872) | Dev negation (n=200) | Dev non-neg (n=672) | Test exploratory (n=1,821) |
|---|---|---|---|---|
| θ0 (init) | 0.5079 ± 0.0120 | 0.4556 ± 0.1176 | 0.5234 ± 0.0465 | 0.5011 ± 0.0062 |
| Num only N_G(θ0) | 0.6802 ± 0.0077 | 0.6319 ± 0.0165 | 0.6946 ± 0.0100 | 0.6763 ± 0.0119 |
| LLM only (K=1) | 0.6876 ± 0.0122 | 0.6338 ± 0.0291 | 0.7037 ± 0.0125 | 0.6673 ± 0.0128 |
| LLM only (K=2) | 0.6899 ± 0.0069 | 0.6488 ± 0.0210 | 0.7022 ± 0.0087 | 0.6752 ± 0.0061 |
| LLM only (K=3) | 0.6919 ± 0.0082 | 0.6550 ± 0.0228 | 0.7029 ± 0.0061 | 0.6755 ± 0.0082 |
| LLM→Num (K=2 matched) | 0.7129 ± 0.0169 | 0.6581 ± 0.0160 | 0.7292 ± 0.0178 | 0.6977 ± 0.0174 |
| LLM→Num (K=3) | 0.7189 ± 0.0114 | 0.6625 ± 0.0158 | 0.7357 ± 0.0110 | 0.7011 ± 0.0140 |
| Num→LLM (K=2) | 0.6921 ± 0.0146 | 0.6450 ± 0.0134 | 0.7061 ± 0.0161 | 0.6831 ± 0.0152 |
| **Matched K=2 Δ_s = Num→LLM − LLM→Num** | **-0.0208 ± 0.0168** | **-0.0131 ± 0.0233** | **-0.0231 ± 0.0159** | **-0.0146 ± 0.0247** |

## (b) `no_attention` Toggle Ablation (`use_attention=True` vs `False`)

| Checkpoint | Dev ON | Dev OFF | Dev (ON − OFF) | Negation-dev ON | Negation-dev OFF | Negation (ON − OFF) | Test ON | Test OFF | Test (ON − OFF) |
|---|---|---|---|---|---|---|---|---|---|
| T_2(θ0) | 0.6899 ± 0.0069 | 0.6147 ± 0.1029 | +0.0753 ± 0.0993 | 0.6488 ± 0.0210 | 0.6369 ± 0.0128 | +0.0119 ± 0.0283 | 0.6752 ± 0.0061 | 0.6106 ± 0.0911 | +0.0647 ± 0.0884 |
| T_3(θ0) | 0.6919 ± 0.0082 | 0.6097 ± 0.0993 | +0.0823 ± 0.0956 | 0.6550 ± 0.0228 | 0.6344 ± 0.0118 | +0.0206 ± 0.0262 | 0.6755 ± 0.0082 | 0.6060 ± 0.0882 | +0.0695 ± 0.0855 |
| N_G(T_2(θ0)) | 0.7129 ± 0.0169 | 0.6654 ± 0.0410 | +0.0474 ± 0.0453 | 0.6581 ± 0.0160 | 0.6069 ± 0.0322 | +0.0513 ± 0.0313 | 0.6977 ± 0.0174 | 0.6598 ± 0.0396 | +0.0379 ± 0.0491 |
| N_G(T_3(θ0)) | 0.7189 ± 0.0114 | 0.6469 ± 0.0496 | +0.0720 ± 0.0526 | 0.6625 ± 0.0158 | 0.6138 ± 0.0263 | +0.0488 ± 0.0253 | 0.7011 ± 0.0140 | 0.6384 ± 0.0472 | +0.0627 ± 0.0554 |
| N_G(θ0) [Num only] | 0.6802 ± 0.0077 | 0.5636 ± 0.0462 | +0.1165 ± 0.0456 | 0.6319 ± 0.0165 | 0.5112 ± 0.1092 | +0.1206 ± 0.1181 | 0.6763 ± 0.0119 | 0.5553 ± 0.0441 | +0.1210 ± 0.0441 |
| T_2(N_G(θ0)) [Num→LLM] | 0.6921 ± 0.0146 | 0.5834 ± 0.0681 | +0.1087 ± 0.0562 | 0.6450 ± 0.0134 | 0.5331 ± 0.1163 | +0.1119 ± 0.1142 | 0.6831 ± 0.0152 | 0.5746 ± 0.0681 | +0.1085 ± 0.0638 |

## (c) Per-Tensor Edit Counts & L2 Update Norms (mean ± SD across 5 seeds)

### Per-Round & Cumulative L2 Update Norms `||Δtensor||_2`

| Transition | E | pos_emb | W_Q | W_K | W_V | b1 | W2 | b2 |
|---|---|---|---|---|---|---|---|---|
| LLM-init round 1 | 26.58 ± 11.38 | 3.68 ± 1.92 | 8.03 ± 10.30 | 4.35 ± 3.00 | 3.33 ± 1.39 | 0.31 ± 0.74 | 6.89 ± 9.40 | 0.18 ± 0.09 |
| LLM-init round 2 | 4.18 ± 2.93 | 1.64 ± 3.16 | 22.19 ± 45.85 | 6.28 ± 15.14 | 0.45 ± 0.94 | 0.02 ± 0.03 | 1.62 ± 3.13 | 0.00 ± 0.00 |
| LLM-init round 3 | 3.05 ± 4.51 | 0.07 ± 0.19 | 0.50 ± 1.41 | 0.88 ± 1.77 | 1.95 ± 5.28 | 0.03 ± 0.07 | 0.90 ± 2.13 | 0.00 ± 0.01 |
| LLM-init cum (T_3 − θ0) | 25.94 ± 9.86 | 5.03 ± 1.89 | 25.55 ± 45.16 | 9.65 ± 14.58 | 4.90 ± 4.48 | 0.32 ± 0.71 | 6.87 ± 10.97 | 0.18 ± 0.09 |
| Num-only cum (N_G − θ0) | 7.01 ± 0.37 | 0.92 ± 0.11 | 2.77 ± 0.31 | 2.71 ± 0.39 | 1.99 ± 0.24 | 0.29 ± 0.09 | 1.11 ± 0.12 | 0.07 ± 0.04 |
| LLM→Num AdamW (N_G(T_2) − T_2) | 3.98 ± 0.76 | 0.60 ± 0.11 | 0.23 ± 0.08 | 0.36 ± 0.15 | 1.37 ± 0.67 | 0.09 ± 0.03 | 0.41 ± 0.13 | 0.01 ± 0.01 |
| Num→LLM round 1 | 3.39 ± 1.02 | 0.20 ± 0.57 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.03 ± 0.56 | 0.14 ± 0.13 |
| Num→LLM round 2 | 1.59 ± 0.47 | 0.12 ± 0.35 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.79 ± 0.34 | 0.08 ± 0.03 |
| Num→LLM cum (T_2(N_G) − N_G) | 3.81 ± 0.98 | 0.32 ± 0.62 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.80 ± 0.81 | 0.20 ± 0.13 |

### Per-Tensor Changed Parameter Counts (`|Δ| > 1e-6`, mean ± SD / total)

| Transition | E (5128) | pos_emb (192) | W_Q (64) | W_K (64) | W_V (64) | b1 (8) | W2 (16) | b2 (2) |
|---|---|---|---|---|---|---|---|---|
| LLM-init round 1 | 5128.0 ± 0.0 | 192.0 ± 0.0 | 64.0 ± 0.0 | 64.0 ± 0.0 | 64.0 ± 0.0 | 0.5 ± 0.9 | 16.0 ± 0.0 | 2.0 ± 0.0 |
| LLM-init round 2 | 129.5 ± 95.8 | 14.5 ± 27.5 | 1.4 ± 2.3 | 1.5 ± 1.9 | 1.1 ± 1.4 | 0.5 ± 0.9 | 6.2 ± 4.2 | 0.0 ± 0.0 |
| LLM-init round 3 | 39.2 ± 48.0 | 2.9 ± 8.1 | 0.2 ± 0.7 | 0.6 ± 1.1 | 0.8 ± 1.2 | 0.1 ± 0.4 | 4.0 ± 4.0 | 0.2 ± 0.7 |
| LLM-init cum (T_3 − θ0) | 5128.0 ± 0.0 | 192.0 ± 0.0 | 64.0 ± 0.0 | 64.0 ± 0.0 | 64.0 ± 0.0 | 0.6 ± 0.9 | 16.0 ± 0.0 | 2.0 ± 0.0 |
| Num-only cum (N_G − θ0) | 5128.0 ± 0.0 | 192.0 ± 0.0 | 64.0 ± 0.0 | 64.0 ± 0.0 | 64.0 ± 0.0 | 8.0 ± 0.0 | 16.0 ± 0.0 | 2.0 ± 0.0 |
| LLM→Num AdamW (N_G(T_2) − T_2) | 4326.6 ± 1174.4 | 162.0 ± 44.0 | 11.8 ± 10.4 | 11.8 ± 10.4 | 48.5 ± 22.3 | 6.8 ± 1.8 | 13.5 ± 3.7 | 2.0 ± 0.0 |
| Num→LLM round 1 | 516.2 ± 325.5 | 24.0 ± 67.9 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 16.0 ± 0.0 | 1.8 ± 0.7 |
| Num→LLM round 2 | 213.5 ± 118.0 | 24.0 ± 67.9 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 14.5 ± 4.2 | 2.0 ± 0.0 |
| Num→LLM cum (T_2(N_G) − N_G) | 716.1 ± 364.7 | 48.0 ± 88.9 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 16.0 ± 0.0 | 2.0 ± 0.0 |

### Editor Round Summaries Across Seeds 0–4

| Seed | Trajectory | Round | Outcome | Feedback CE | Params Changed | Summary |
|---|---|---|---|---|---|---|
| 0 | LLM from θ0 | 1 | accepted | 0.7246 → 0.5520 | 5532 | Initialize attention-based salience pooling over a movie-review sentiment lexicon with a ReLU negation-flipping head. |
| 0 | LLM from θ0 | 2 | accepted | 0.5520 → 0.5405 | 308 | Calibrate W2 and attention salience to reduce single-word overconfidence, soften the bare-negation penalty, and refine ambiguous and missing movie-review lexicon entries. |
| 0 | LLM from θ0 | 3 | rejected | 0.5405 → 0.5405 | 34 | Fix negation-head gain and threshold activation in W_V/W2, soften ambiguous concessive lexicon words, and add a small negative prior in b2 to counter lexicon positive bias. |
| 0 | Num → LLM | 1 | accepted | 0.5715 → 0.4983 | 426 | Calibrate output temperature (2x) and slight class bias, realign inverted/weak sentiment word embeddings along the learned sentiment axis, and dampen spurious sentiment on neutral words. |
| 0 | Num → LLM | 2 | accepted | 0.4983 → 0.4951 | 298 | Dampen extreme spurious polarities on high-frequency neutral words and [UNK], realign inverted/weak sentiment words along the effective sentiment axis, and apply mild logit calibration. |
| 1 | LLM from θ0 | 1 | accepted | 0.6917 → 0.5779 | 5530 | Zero out random weights, build a 4-tier positive/negative/negation lexicon in E[:, 0..2] with constant query E[:, 7]=1, and wire attention and W2 for length-invariant sentiment and negation pooling. |
| 1 | LLM from θ0 | 2 | accepted | 0.5779 → 0.5568 | 232 | Separate soft negators from direct negative-polarity words, sharpen attention keys and value scaling for better length invariance and calibration, and refine sentiment lexicon weights. |
| 1 | LLM from θ0 | 3 | accepted | 0.5568 → 0.5488 | 49 | Calibrate standalone negation weights, sharpen attention pooling for better long-sentence invariance, and refine ambiguous positive and negative lexicon entries. |
| 1 | Num → LLM | 1 | accepted | 0.5361 → 0.4825 | 460 | Calibrate logit temperature (scale W2 and b2 by 1.45), fix erroneously positive 'without', neutralize negative bias in '[UNK]' and 'movie', and strengthen under-weighted positive and negative sentiment tokens along the model's learned sentiment axis. |
| 1 | Num → LLM | 2 | accepted | 0.4825 → 0.4393 | 130 | Further calibrate logit temperature (scale W2 and b2 by 1.38), shrink spuriously weighted neutral tokens toward zero, and adjust a few under-weighted sentiment tokens along the model's effective sentiment axis. |
| 2 | LLM from θ0 | 1 | accepted | 0.6949 → 0.5521 | 5532 | Initialize semantic embeddings for positive, negative, and negation tokens, wire self-attention so positive tokens attend to negations to flip sentiment, and add a piecewise-linear calibrated readout. |
| 2 | LLM from θ0 | 2 | accepted | 0.5521 → 0.5317 | 179 | Add position-local negation attention using sinusoidal pos_emb in d4/d6, route negated positives through saturated negative dims d1/d5, soften readout saturation, and refine sentiment lexicon weights. |
| 2 | LLM from θ0 | 3 | rejected | 0.5317 → 0.5317 | 68 | Lower positive saturation threshold to curb false-positive overconfidence, soften standalone negation penalties, moderate overweighted ambiguous words, and add missing review sentiment cues. |
| 2 | Num → LLM | 1 | accepted | 0.5353 → 0.4838 | 298 | Scale W2 and b2 by 1.45 to correct underconfidence, align under-weighted/mis-signed positive and negative sentiment tokens along the model's sentiment direction, and damp three noisy neutral nouns. |
| 2 | Num → LLM | 2 | accepted | 0.4838 → 0.4517 | 338 | Scale W2 and b2 by 1.20 with a slight negative bias correction, strengthen under-weighted/mis-signed positive and negative sentiment tokens along the embedding sentiment axis, and damp five noisy neutral tokens. |
| 3 | LLM from θ0 | 1 | accepted | 0.6921 → 0.6129 | 5530 | Initialize a clean sentiment lexicon in E (d0=pos, d1=neg, d2=negation), wire single-head attention so negation tokens attend to sentiment words into d3/d4, and calibrate W2 to flip negated sentiment. |
| 3 | LLM from θ0 | 2 | accepted | 0.6129 → 0.5448 | 129 | Add sinusoidal+linear positional encodings in d5-d7 so normal tokens self-attend and negation tokens attend only to the next 1-3 tokens, recalibrate W2, and refine ambiguous/missing sentiment lexicon weights. |
| 3 | LLM from θ0 | 3 | accepted | 0.5448 → 0.5256 | 36 | Calibrate W2 with stronger negative-sentiment precision and slightly softer standalone negation, wire lack/lacks/lacking/devoid as forward-negating negative cues, and refine ambiguous lexicon weights. |
| 3 | Num → LLM | 1 | accepted | 0.5747 → 0.4801 | 226 | Scale W2 and b2 by 2.4 to fix severe logit underconfidence, and align weak or wrong-signed unambiguous sentiment word embeddings with the learned sentiment axis. |
| 3 | Num → LLM | 2 | accepted | 0.4801 → 0.4507 | 242 | Scale W2 and b2 by 1.4 to further fix logit underconfidence, and align 28 remaining weak or mixed-sign unambiguous sentiment word embeddings with the learned sentiment axis. |
| 4 | LLM from θ0 | 1 | accepted | 0.6925 → 0.5790 | 5530 | Initialize clean semantic dimensions with salience-based self-attention for length-invariant sentiment aggregation, negation gating through W_V/ReLU/W2, and a tiered movie-review sentiment lexicon in E. |
| 4 | LLM from θ0 | 2 | invalid | 0.5790 → 0.5790 | 0 | Calibrate W2 logits, separate mild grammatical negators from strong privatives with a b1[5] threshold and sharper W_V negation gating, and refine ambiguous/missing lexicon entries in E. |
| 4 | LLM from θ0 | 3 | accepted | 0.5790 → 0.5703 | 89 | Calibrate W2/W_K confidence, add a b1[5] threshold to prevent standalone grammatical negators (not/n't/never/without) from over-penalizing positive reviews while moving privatives to d1, and refine ambiguous lexicon weights in E. |
| 4 | Num → LLM | 1 | accepted | 0.5369 → 0.4974 | 276 | Shift inverted and under-trained sentiment word embeddings along the learned sentiment axis and calibrate under-confident output logits by scaling W2 and b2 by 1.45. |
| 4 | Num → LLM | 2 | accepted | 0.4974 → 0.4838 | 55 | Further calibrate output logits by scaling W2 and b2 by 1.25, and strengthen under-trained/inverted negative cues (without, not, barely, hardly, cold, neither, rarely) along the effective sentiment axis. |
| 5 | LLM from θ0 | 1 | accepted | 0.6976 → 0.5751 | 5530 | Assign semantic roles to embedding dims (pos/neg sentiment, salience key, constant query, attention-pooled pos/neg), wire salience-weighted self-attention and balanced readout W2/b2, and populate tiered sentiment and negation embeddings across the vocabulary. |
| 5 | LLM from θ0 | 2 | accepted | 0.5751 → 0.5491 | 130 | Recalibrate W2 readout scale, soften over-weighted negations (not/n't/never) and topic-ambiguous positive words, strengthen without/no, and add missed sentiment and movie-review cues (including shallow). |
| 5 | LLM from θ0 | 3 | accepted | 0.5491 → 0.5484 | 67 | Add a gentle recency ramp in pos_emb key salience for concessive movie-review structure, rebalance W2 between mean and attention-pooled sentiment, and clean up ambiguous or over-weighted tokens. |
| 5 | Num → LLM | 1 | accepted | 0.5382 → 0.4731 | 600 | Calibrate logit temperature by scaling W2 and b2 by 1.55, strengthen under-weighted positive and negative sentiment tokens along the model's sentiment axis, and dampen spurious weights on neutral tokens. |
| 5 | Num → LLM | 2 | accepted | 0.4731 → 0.4481 | 209 | Further calibrate logit temperature by scaling W2 and b2 by 1.35, dampen spurious sentiment weights on neutral tokens, and gently reinforce under-weighted positive and negative tokens along the model's sentiment axis. |
| 6 | LLM from θ0 | 1 | accepted | 0.6979 → 0.5732 | 5530 | Zero random weights and build a salience-attention sentiment classifier with calibrated positive, negative, and negation lexicon tiers. |
| 6 | LLM from θ0 | 2 | accepted | 0.5732 → 0.5682 | 170 | Soften attention salience sharpness so multiple sentiment words combine additively, calibrate negation weights, and refine noisy/missing lexicon entries. |
| 6 | LLM from θ0 | 3 | accepted | 0.5682 → 0.5480 | 144 | Add an attention-based negation-flip circuit so positive tokens attend to negations, calibrate W2 logit scale from 0.40 to 0.50, and soften idiomatic/ambiguous lexicon entries. |
| 6 | Num → LLM | 1 | accepted | 0.5666 → 0.5356 | 986 | Zero noisy pos_emb and [UNK]/neutral token bias, align ~90 mislearned or weak sentiment embeddings in E with the model's sentiment axis, and calibrate W2/b2. |
| 6 | Num → LLM | 2 | accepted | 0.5356 → 0.5061 | 150 | Rebalance W2 negative-dimension gain (d0, d1 x1.55) with centered b2, align remaining miscalibrated positive/negative sentiment tokens in E, and dampen overfit neutral tokens. |
| 7 | LLM from θ0 | 1 | accepted | 0.6910 → 0.5815 | 5530 | Zero out random weights and build a salience-pooling self-attention sentiment classifier with tiered positive/negative/negation lexicons and ReLU negation-interaction head. |
| 7 | LLM from θ0 | 2 | accepted | 0.5815 → 0.5780 | 90 | Calibrate attention sharpness and readout scale, separate inherent negative-absence words from clausal negators while reducing standalone negation penalty, and refine the sentiment lexicon. |
| 7 | LLM from θ0 | 3 | rejected | 0.5780 → 0.5780 | 44 | Reduce standalone clausal-negation penalty while preserving positive-sentiment cancellation, gently calibrate attention and readout scales, and moderate polysemous/topic lexicon weights. |
| 7 | Num → LLM | 1 | accepted | 0.5109 → 0.4628 | 1192 | Boost underweighted positive and negative sentiment tokens along the model's sentiment axis, shrink spuriously-biased neutral token embeddings, and mildly sharpen W2. |
| 7 | Num → LLM | 2 | accepted | 0.4628 → 0.4538 | 610 | Calibrate output logits by scaling W2 and b2 by 1.35, dampen noisy positional embeddings, shrink spuriously biased neutral token embeddings, and mildly boost remaining underweighted positive and negative sentiment tokens. |
