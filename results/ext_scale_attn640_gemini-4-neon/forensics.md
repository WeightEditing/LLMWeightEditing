# Mechanistic Forensics: `attn640` (`ext_scale_attn640_gemini-4-neon`, seeds 0–4)

Slice sizes: dev=872, dev negation=200, dev non-negation=672; exploratory test=1821 (neg=371, non-neg=1450).

## (a) Accuracy Across Conditions & Slices (mean ± SD, 5 seeds)

| Condition | Dev overall (n=872) | Dev negation (n=200) | Dev non-neg (n=672) | Test exploratory (n=1,821) |
|---|---|---|---|---|
| θ0 (init) | 0.5048 ± 0.0141 | 0.5020 ± 0.1301 | 0.5057 ± 0.0522 | 0.5031 ± 0.0070 |
| Num only N_G(θ0) | 0.6814 ± 0.0088 | 0.6320 ± 0.0205 | 0.6961 ± 0.0118 | 0.6756 ± 0.0156 |
| LLM only (K=1) | 0.6844 ± 0.0131 | 0.6250 ± 0.0339 | 0.7021 ± 0.0108 | 0.6617 ± 0.0103 |
| LLM only (K=2) | 0.6892 ± 0.0074 | 0.6550 ± 0.0242 | 0.6994 ± 0.0069 | 0.6741 ± 0.0072 |
| LLM only (K=3) | 0.6915 ± 0.0068 | 0.6560 ± 0.0243 | 0.7021 ± 0.0049 | 0.6741 ± 0.0090 |
| LLM→Num (K=2 matched) | 0.7087 ± 0.0207 | 0.6560 ± 0.0192 | 0.7244 ± 0.0214 | 0.6926 ± 0.0207 |
| LLM→Num (K=3) | 0.7167 ± 0.0128 | 0.6630 ± 0.0202 | 0.7327 ± 0.0114 | 0.6958 ± 0.0156 |
| Num→LLM (K=2) | 0.6862 ± 0.0136 | 0.6410 ± 0.0119 | 0.6997 ± 0.0160 | 0.6783 ± 0.0176 |
| **Matched K=2 Δ_s = Num→LLM − LLM→Num** | **-0.0225 ± 0.0196** | **-0.0150 ± 0.0242** | **-0.0247 ± 0.0194** | **-0.0143 ± 0.0317** |

## (b) `no_attention` Toggle Ablation (`use_attention=True` vs `False`)

| Checkpoint | Dev ON | Dev OFF | Dev (ON − OFF) | Negation-dev ON | Negation-dev OFF | Negation (ON − OFF) | Test ON | Test OFF | Test (ON − OFF) |
|---|---|---|---|---|---|---|---|---|---|
| T_2(θ0) | 0.6892 ± 0.0074 | 0.6062 ± 0.1055 | +0.0830 ± 0.1018 | 0.6550 ± 0.0242 | 0.6320 ± 0.0110 | +0.0230 ± 0.0266 | 0.6741 ± 0.0072 | 0.6040 ± 0.0942 | +0.0702 ± 0.0914 |
| T_3(θ0) | 0.6915 ± 0.0068 | 0.5993 ± 0.0996 | +0.0922 ± 0.0963 | 0.6560 ± 0.0243 | 0.6290 ± 0.0089 | +0.0270 ± 0.0268 | 0.6741 ± 0.0090 | 0.5970 ± 0.0889 | +0.0771 ± 0.0866 |
| N_G(T_2(θ0)) | 0.7087 ± 0.0207 | 0.6718 ± 0.0300 | +0.0369 ± 0.0404 | 0.6560 ± 0.0192 | 0.5980 ± 0.0391 | +0.0580 ± 0.0388 | 0.6926 ± 0.0207 | 0.6643 ± 0.0357 | +0.0283 ± 0.0481 |
| N_G(T_3(θ0)) | 0.7167 ± 0.0128 | 0.6649 ± 0.0435 | +0.0518 ± 0.0455 | 0.6630 ± 0.0202 | 0.6190 ± 0.0216 | +0.0440 ± 0.0119 | 0.6958 ± 0.0156 | 0.6526 ± 0.0437 | +0.0432 ± 0.0516 |
| N_G(θ0) [Num only] | 0.6814 ± 0.0088 | 0.5656 ± 0.0551 | +0.1158 ± 0.0547 | 0.6320 ± 0.0205 | 0.5390 ± 0.1249 | +0.0930 ± 0.1408 | 0.6756 ± 0.0156 | 0.5596 ± 0.0522 | +0.1160 ± 0.0517 |
| T_2(N_G(θ0)) [Num→LLM] | 0.6862 ± 0.0136 | 0.5704 ± 0.0609 | +0.1158 ± 0.0497 | 0.6410 ± 0.0119 | 0.5390 ± 0.1199 | +0.1020 ± 0.1233 | 0.6783 ± 0.0176 | 0.5630 ± 0.0578 | +0.1153 ± 0.0563 |

## (c) Per-Tensor Edit Counts & L2 Update Norms (mean ± SD across 5 seeds)

### Per-Round & Cumulative L2 Update Norms `||Δtensor||_2`

| Transition | E | pos_emb | W_Q | W_K | W_V | b1 | W2 | b2 |
|---|---|---|---|---|---|---|---|---|
| LLM-init round 1 | 29.78 ± 13.54 | 2.85 ± 2.03 | 9.54 ± 13.18 | 5.02 ± 3.64 | 3.26 ± 1.58 | 0.49 ± 0.92 | 9.98 ± 11.08 | 0.15 ± 0.11 |
| LLM-init round 2 | 4.07 ± 3.86 | 2.62 ± 3.77 | 35.22 ± 55.79 | 9.76 ± 18.98 | 0.68 ± 1.17 | 0.03 ± 0.04 | 2.43 ± 3.86 | 0.00 ± 0.00 |
| LLM-init round 3 | 1.92 ± 2.32 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.41 ± 0.75 | 0.11 ± 0.16 | 0.04 ± 0.09 | 1.38 ± 2.68 | 0.01 ± 0.01 |
| LLM-init cum (T_3 − θ0) | 28.66 ± 11.63 | 5.01 ± 2.49 | 37.49 ± 55.58 | 13.15 ± 18.13 | 3.64 ± 1.46 | 0.51 ± 0.87 | 10.03 ± 13.31 | 0.15 ± 0.11 |
| Num-only cum (N_G − θ0) | 7.02 ± 0.45 | 0.95 ± 0.12 | 2.79 ± 0.35 | 2.72 ± 0.36 | 1.99 ± 0.28 | 0.27 ± 0.09 | 1.07 ± 0.12 | 0.05 ± 0.03 |
| LLM→Num AdamW (N_G(T_2) − T_2) | 3.93 ± 0.86 | 0.58 ± 0.13 | 0.24 ± 0.09 | 0.37 ± 0.20 | 1.43 ± 0.69 | 0.08 ± 0.03 | 0.38 ± 0.09 | 0.01 ± 0.01 |
| Num→LLM round 1 | 2.67 ± 0.27 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.18 ± 0.67 | 0.16 ± 0.16 |
| Num→LLM round 2 | 1.61 ± 0.61 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.78 ± 0.44 | 0.08 ± 0.04 |
| Num→LLM cum (T_2(N_G) − N_G) | 3.15 ± 0.49 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.97 ± 1.02 | 0.24 ± 0.16 |

### Per-Tensor Changed Parameter Counts (`|Δ| > 1e-6`, mean ± SD / total)

| Transition | E (5128) | pos_emb (192) | W_Q (64) | W_K (64) | W_V (64) | b1 (8) | W2 (16) | b2 (2) |
|---|---|---|---|---|---|---|---|---|
| LLM-init round 1 | 5128.0 ± 0.0 | 192.0 ± 0.0 | 64.0 ± 0.0 | 64.0 ± 0.0 | 64.0 ± 0.0 | 0.8 ± 1.1 | 16.0 ± 0.0 | 2.0 ± 0.0 |
| LLM-init round 2 | 132.6 ± 122.7 | 23.2 ± 32.7 | 2.0 ± 2.8 | 2.2 ± 2.2 | 1.6 ± 1.5 | 0.8 ± 1.1 | 7.2 ± 4.4 | 0.0 ± 0.0 |
| LLM-init round 3 | 28.0 ± 32.5 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.8 ± 1.3 | 1.0 ± 1.4 | 0.2 ± 0.4 | 4.4 ± 4.3 | 0.4 ± 0.9 |
| LLM-init cum (T_3 − θ0) | 5128.0 ± 0.0 | 192.0 ± 0.0 | 64.0 ± 0.0 | 64.0 ± 0.0 | 64.0 ± 0.0 | 1.0 ± 1.0 | 16.0 ± 0.0 | 2.0 ± 0.0 |
| Num-only cum (N_G − θ0) | 5128.0 ± 0.0 | 192.0 ± 0.0 | 64.0 ± 0.0 | 64.0 ± 0.0 | 64.0 ± 0.0 | 8.0 ± 0.0 | 16.0 ± 0.0 | 2.0 ± 0.0 |
| LLM→Num AdamW (N_G(T_2) − T_2) | 4615.0 ± 1146.5 | 172.8 ± 42.9 | 15.2 ± 12.1 | 15.2 ± 12.1 | 54.4 ± 21.5 | 7.2 ± 1.8 | 14.4 ± 3.6 | 2.0 ± 0.0 |
| Num→LLM round 1 | 319.2 ± 100.8 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 16.0 ± 0.0 | 2.0 ± 0.0 |
| Num→LLM round 2 | 194.6 ± 117.8 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 16.0 ± 0.0 | 2.0 ± 0.0 |
| Num→LLM cum (T_2(N_G) − N_G) | 512.6 ± 155.4 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 16.0 ± 0.0 | 2.0 ± 0.0 |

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
