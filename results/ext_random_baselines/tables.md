# Statistical Baselines & Feature-Permutation Control ($0 CPU)

- **SD convention:** All `± SD` values use sample standard deviation (`ddof=1`), matching `scripts/analyze.py`.
- **Hyperparameters:** `logreg` (`lr=1e-3, wd=0`), `mlp` (`lr=3e-4, wd=0.01`), `deepmlp` (`lr=3e-4, wd=0.01`), `attn640` (`lr=3e-4, wd=0`); all use `G=1,000`, `batch_size=64`.
- **Test convention:** `results/main` (`mlp`, Claude `high`) test is frozen-protocol `test`; all non-main test evaluations are exploratory (`test*`).
- **Verification:** Deterministic `N_G(θ0)` replay matched saved `num_only.npz` (`max diff < 1e-5`, exact `0.00e+00` on all rungs) and all reproduced `Num only` and `LLM→Num` metrics matched `results/overnight_digest.md` to `< 1e-4`.

---

## 1. 50-Seed Random-Init `Num only` Distribution (Seeds `1000..1049`)

| Arch (`lr, wd`) | Dev mean ± SD | Dev 95th pct | Dev max | Test* mean ± SD | Test* 95th pct | Test* max |
|---|---|---|---|---|---|---|
| `logreg` (`1e-3, 0`) | 0.6772 ± 0.0039 | 0.6823 | 0.6858 | 0.6544 ± 0.0037 | 0.6601 | 0.6634 |
| `mlp` (`3e-4, 0.01`) | 0.6695 ± 0.0042 | 0.6743 | 0.6766 | 0.6519 ± 0.0040 | 0.6580 | 0.6595 |
| `deepmlp` (`3e-4, 0.01`) | 0.6711 ± 0.0070 | 0.6835 | 0.6869 | 0.6478 ± 0.0059 | 0.6582 | 0.6617 |
| `attn640` (`3e-4, 0`) | 0.6753 ± 0.0104 | 0.6887 | 0.6938 | 0.6739 ± 0.0114 | 0.6870 | 0.6985 |

### `LLM→Num` Mean vs. 50-Seed `Num only` Distribution

*(Empirical percentile = `100 × count(seed_acc ≤ LLM→Num_mean) / 50`; `z = (LLM→Num_mean − dist_mean) / dist_sd`.)*

| Rung / Editor / `K` | `LLM→Num` Dev (mean ± SD) | Dev pct (`n≤/50`) | Dev `z` | `LLM→Num` Test* (mean ± SD) | Test* pct (`n≤/50`) | Test* `z` |
|---|---|---|---|---|---|---|
| Rung 1: `logreg` (Neon `med`, s0–4, `K=2`) | 0.6924 ± 0.0067 | 100.0% (50/50) | +3.90 | 0.6704 ± 0.0071 (Test*) | 100.0% (50/50) | +4.31 |
| Rung 2a: `mlp` (Claude `high` `main`, s0–4, `K=2`) | 0.6819 ± 0.0114 | 100.0% (50/50) | +2.93 | 0.6684 ± 0.0092 (Test) | 100.0% (50/50) | +4.13 |
| Rung 2a: `mlp` (Claude `high` `main`, s0–4, `K=10`) | 0.6766 ± 0.0033 | 100.0% (50/50) | +1.68 | 0.6624 ± 0.0032 (Test) | 100.0% (50/50) | +2.62 |
| Rung 2b: `mlp` (Neon `med` `pilot`, s100–102, `K=2`) | 0.6896 ± 0.0107 | 100.0% (50/50) | +4.76 | 0.6681 ± 0.0078 (Test*) | 100.0% (50/50) | +4.05 |
| Rung 3: `deepmlp` (Neon `med`, s0–7, `K=2`) | 0.6897 ± 0.0143 | 100.0% (50/50) | +2.66 | 0.6728 ± 0.0072 (Test*) | 100.0% (50/50) | +4.20 |
| Rung 4: `attn640` (Neon `med`, s0–7, `K=2`) | 0.7129 ± 0.0169 | 100.0% (50/50) | +3.62 | 0.6977 ± 0.0174 (Test*) | 98.0% (49/50) | +2.09 |
| Rung 4: `attn640` (Neon `med`, s0–7, `K=3`) | 0.7189 ± 0.0114 | 100.0% (50/50) | +4.20 | 0.7011 ± 0.0140 (Test*) | 100.0% (50/50) | +2.39 |

---

## 2. Best-of-`M` Random Restarts (`M ∈ {5, 10, 50}` from the 50-Seed Pool)

*(Sampling scheme: for `M ∈ {5, 10}`, `100` draws without replacement from the 50 seeds `1000..1049`, reporting `mean ± SD` (`ddof=1`); for `M=50`, exact deterministic selection over the full 50-seed pool.)*

| Arch | `M` | Select by Feedback CE: Dev | Select by Feedback CE: Test* | Select by Dev CE (Oracle): Dev | Select by Dev CE (Oracle): Test* |
|---|---|---|---|---|---|
| `logreg` | 5 | 0.6774 ± 0.0030 | 0.6560 ± 0.0049 | 0.6787 ± 0.0032 | 0.6561 ± 0.0043 |
| `logreg` | 10 | 0.6769 ± 0.0030 | 0.6545 ± 0.0051 | 0.6776 ± 0.0028 | 0.6555 ± 0.0044 |
| `logreg` | 50 | 0.6720 (full 50) | 0.6518 (full 50) | 0.6743 (full 50) | 0.6546 (full 50) |
| `mlp` | 5 | 0.6700 ± 0.0045 | 0.6515 ± 0.0045 | 0.6711 ± 0.0027 | 0.6517 ± 0.0049 |
| `mlp` | 10 | 0.6706 ± 0.0041 | 0.6518 ± 0.0037 | 0.6712 ± 0.0028 | 0.6538 ± 0.0046 |
| `mlp` | 50 | 0.6743 (full 50) | 0.6491 (full 50) | 0.6732 (full 50) | 0.6568 (full 50) |
| `deepmlp` | 5 | 0.6689 ± 0.0051 | 0.6444 ± 0.0055 | 0.6722 ± 0.0064 | 0.6483 ± 0.0055 |
| `deepmlp` | 10 | 0.6699 ± 0.0055 | 0.6457 ± 0.0046 | 0.6760 ± 0.0067 | 0.6508 ± 0.0053 |
| `deepmlp` | 50 | 0.6686 (full 50) | 0.6431 (full 50) | 0.6766 (full 50) | 0.6546 (full 50) |
| `attn640` | 5 | 0.6807 ± 0.0084 | 0.6790 ± 0.0079 | 0.6825 ± 0.0058 | 0.6800 ± 0.0092 |
| `attn640` | 10 | 0.6796 ± 0.0093 | 0.6756 ± 0.0084 | 0.6815 ± 0.0079 | 0.6779 ± 0.0119 |
| `attn640` | 50 | 0.6778 (full 50) | 0.6771 (full 50) | 0.6697 (full 50) | 0.6606 (full 50) |

---

## 3. Feature-Permuted `T_K(θ0)` Control (5 Permutations per Saved Seed)

*(Permutes TF-IDF feature columns of `W1` for `logreg`/`mlp`/`deepmlp`, or the 640 non-special word rows of `E` keeping `[UNK]` fixed for `attn640`, preserving all norms, biases, and other tensors, then runs AdamW `G=1,000` with each seed's exact batch order. Each seed's `Permuted-T_K → Num` value is the mean of its 5 permutations; table reports mean ± SD across saved seeds and paired seed-level gaps `± SD`.)*

| Rung / Editor / `K` | Step-100 Dev: `Num` / `Perm→Num` / `LLM→Num` | Final Dev: `Num` / `Perm→Num` / `LLM→Num` | Paired Dev Gap `(LLM→Num − Perm→Num)` | Final Test*: `Num` / `Perm→Num` / `LLM→Num` | Paired Test* Gap `(LLM→Num − Perm→Num)` |
|---|---|---|---|---|---|
| Rung 1: `logreg` (Neon `med`, s0–4, `K=2`) | 0.6200 / 0.5178 / 0.6798 | 0.6743 / 0.5891 / 0.6924 | +0.1033 ± 0.0151 (5/5+) | 0.6558 / 0.5758 / 0.6704 | +0.0946 ± 0.0122 (5/5+) |
| Rung 2a: `mlp` (Claude `high` `main`, s0–4, `K=2`) | 0.5278 / 0.5333 / 0.6394 | 0.6679 / 0.6616 / 0.6819 | +0.0203 ± 0.0147 (4/5+) | 0.6523 / 0.6412 / 0.6684 | +0.0272 ± 0.0142 (5/5+) |
| Rung 2a: `mlp` (Claude `high` `main`, s0–4, `K=10`) | 0.5278 / 0.5105 / 0.6500 | 0.6679 / 0.6581 / 0.6766 | +0.0185 ± 0.0104 (5/5+) | 0.6523 / 0.6368 / 0.6624 | +0.0255 ± 0.0054 (5/5+) |
| Rung 2b: `mlp` (Neon `med` `pilot`, s100–102, `K=2`) | 0.4912 / 0.5049 / 0.6774 | 0.6716 / 0.5541 / 0.6896 | +0.1356 ± 0.0415 (3/3+) | 0.6498 / 0.5426 / 0.6681 | +0.1255 ± 0.0452 (3/3+) |
| Rung 3: `deepmlp` (Neon `med`, s0–7, `K=2`) | 0.5125 / 0.5034 / 0.6704 | 0.6703 / 0.5945 / 0.6897 | +0.0952 ± 0.0318 (8/8+) | 0.6498 / 0.5830 / 0.6728 | +0.0898 ± 0.0316 (8/8+) |
| Rung 4: `attn640` (Neon `med`, s0–7, `K=2`) | 0.5083 / 0.5264 / 0.6988 | 0.6802 / 0.6096 / 0.7129 | +0.1033 ± 0.0548 (8/8+) | 0.6763 / 0.5983 / 0.6977 | +0.0994 ± 0.0537 (8/8+) |
| Rung 4: `attn640` (Neon `med`, s0–7, `K=3`) | 0.5083 / 0.5259 / 0.6972 | 0.6802 / 0.6179 / 0.7189 | +0.1009 ± 0.0351 (8/8+) | 0.6763 / 0.6070 / 0.7011 | +0.0941 ± 0.0397 (8/8+) |

### Detailed `Permuted-T_K → Num` Breakdown (`mean ± SD` across seeds)

| Rung / Editor / `K` | `Num only` Step-100 Dev | `Perm→Num` Step-100 Dev | `LLM→Num` Step-100 Dev | `Perm→Num` Dev | `Perm→Num` Test* | `Perm→Num − Num only` (Dev / Test*) |
|---|---|---|---|---|---|---|
| Rung 1: `logreg` (Neon `med`, s0–4, `K=2`) | 0.6200 ± 0.0241 | 0.5178 ± 0.0127 | 0.6798 ± 0.0027 | 0.5891 ± 0.0102 | 0.5758 ± 0.0059 | -0.0852 ± 0.0088 / -0.0800 ± 0.0095 |
| Rung 2a: `mlp` (Claude `high` `main`, s0–4, `K=2`) | 0.5278 ± 0.0491 | 0.5333 ± 0.0501 | 0.6394 ± 0.0199 | 0.6616 ± 0.0103 | 0.6412 ± 0.0080 | -0.0063 ± 0.0116 / -0.0111 ± 0.0072 |
| Rung 2a: `mlp` (Claude `high` `main`, s0–4, `K=10`) | 0.5278 ± 0.0491 | 0.5105 ± 0.0171 | 0.6500 ± 0.0125 | 0.6581 ± 0.0103 | 0.6368 ± 0.0046 | -0.0098 ± 0.0110 / -0.0154 ± 0.0051 |
| Rung 2b: `mlp` (Neon `med` `pilot`, s100–102, `K=2`) | 0.4912 ± 0.0007 | 0.5049 ± 0.0079 | 0.6774 ± 0.0067 | 0.5541 ± 0.0432 | 0.5426 ± 0.0425 | -0.1176 ± 0.0448 / -0.1072 ± 0.0432 |
| Rung 3: `deepmlp` (Neon `med`, s0–7, `K=2`) | 0.5125 ± 0.0223 | 0.5034 ± 0.0121 | 0.6704 ± 0.0086 | 0.5945 ± 0.0324 | 0.5830 ± 0.0302 | -0.0758 ± 0.0376 / -0.0668 ± 0.0319 |
| Rung 4: `attn640` (Neon `med`, s0–7, `K=2`) | 0.5083 ± 0.0155 | 0.5264 ± 0.0355 | 0.6988 ± 0.0088 | 0.6096 ± 0.0462 | 0.5983 ± 0.0454 | -0.0706 ± 0.0473 / -0.0781 ± 0.0424 |
| Rung 4: `attn640` (Neon `med`, s0–7, `K=3`) | 0.5083 ± 0.0155 | 0.5259 ± 0.0338 | 0.6972 ± 0.0084 | 0.6179 ± 0.0302 | 0.6070 ± 0.0314 | -0.0622 ± 0.0306 / -0.0693 ± 0.0287 |
