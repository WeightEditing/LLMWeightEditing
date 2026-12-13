# Trajectory, Alignment, Budget & McNemar Analysis

## Dataset / Run: `results/main` (arch=`mlp`, seeds=[0, 1, 2, 3, 4], max replay diff=`0.00e+00`)

### 1. Direction Alignment: cos(Δθ_k, −∇L(θ_{k−1}))

| Trajectory | Round / Scope | cos w/ −∇L_fb (full) | cos w/ −∇L_pool (full) | cos w/ −∇L_dev (full) | cos w/ −∇L_fb (W1/E) | cos w/ −∇L_pool (W1/E) | cos w/ −∇L_dev (W1/E) | accepted |
|---|---|---|---|---|---|---|---|---|
| LLM only | round 1 | 0.019 ± 0.006 | 0.019 ± 0.008 | 0.019 ± 0.004 | 0.038 ± 0.004 | 0.075 ± 0.014 | 0.069 ± 0.011 | 3/5 |
| LLM only | round 2 | 0.103 ± 0.094 | 0.056 ± 0.068 | 0.028 ± 0.058 | 0.213 ± 0.192 | 0.139 ± 0.138 | 0.033 ± 0.135 | 4/5 |
| LLM only | round 3 | 0.067 ± 0.039 | 0.014 ± 0.020 | 0.002 ± 0.017 | 0.145 ± 0.090 | 0.029 ± 0.050 | -0.001 ± 0.056 | 5/5 |
| LLM only | round 4 | 0.129 ± 0.018 | 0.014 ± 0.020 | 0.002 ± 0.012 | 0.276 ± 0.029 | 0.031 ± 0.066 | -0.008 ± 0.062 | 5/5 |
| LLM only | round 5 | 0.122 ± 0.027 | -0.006 ± 0.018 | -0.024 ± 0.026 | 0.268 ± 0.052 | -0.016 ± 0.053 | -0.091 ± 0.093 | 5/5 |
| LLM only | round 6 | 0.104 ± 0.023 | -0.012 ± 0.042 | -0.031 ± 0.025 | 0.220 ± 0.047 | -0.029 ± 0.097 | -0.102 ± 0.052 | 5/5 |
| LLM only | round 7 | 0.077 ± 0.030 | 0.011 ± 0.021 | -0.011 ± 0.018 | 0.180 ± 0.067 | 0.044 ± 0.086 | -0.031 ± 0.069 | 4/5 |
| LLM only | round 8 | 0.047 ± 0.010 | -0.011 ± 0.037 | 0.001 ± 0.029 | 0.110 ± 0.036 | -0.026 ± 0.078 | -0.007 ± 0.076 | 5/5 |
| LLM only | round 9 | 0.052 ± 0.025 | -0.006 ± 0.017 | 0.001 ± 0.027 | 0.120 ± 0.069 | -0.023 ± 0.030 | -0.019 ± 0.045 | 5/5 |
| LLM only | round 10 | 0.040 ± 0.027 | -0.019 ± 0.022 | -0.022 ± 0.018 | 0.098 ± 0.065 | -0.045 ± 0.051 | -0.074 ± 0.054 | 5/5 |
| **LLM only** | **accepted mean** | **0.078 ± 0.048** | **0.004 ± 0.035** | **-0.005 ± 0.030** | **0.171 ± 0.101** | **0.012 ± 0.084** | **-0.028 ± 0.081** | — |
| Num → LLM | round 1 | 0.107 ± 0.023 | 0.031 ± 0.071 | 0.016 ± 0.019 | 0.115 ± 0.026 | 0.091 ± 0.203 | 0.025 ± 0.032 | 5/5 |
| Num → LLM | round 2 | 0.099 ± 0.085 | -0.013 ± 0.016 | 0.015 ± 0.029 | 0.110 ± 0.097 | -0.037 ± 0.055 | 0.030 ± 0.058 | 5/5 |
| Num → LLM | round 3 | 0.166 ± 0.039 | -0.033 ± 0.012 | 0.029 ± 0.032 | 0.192 ± 0.039 | -0.093 ± 0.049 | 0.056 ± 0.062 | 5/5 |
| Num → LLM | round 4 | 0.094 ± 0.042 | -0.005 ± 0.039 | 0.029 ± 0.037 | 0.113 ± 0.052 | -0.002 ± 0.108 | 0.050 ± 0.066 | 5/5 |
| Num → LLM | round 5 | 0.128 ± 0.055 | -0.053 ± 0.032 | 0.037 ± 0.043 | 0.154 ± 0.062 | -0.144 ± 0.097 | 0.060 ± 0.055 | 5/5 |
| Num → LLM | round 6 | 0.102 ± 0.048 | -0.007 ± 0.024 | 0.011 ± 0.042 | 0.128 ± 0.062 | -0.017 ± 0.054 | 0.012 ± 0.073 | 5/5 |
| Num → LLM | round 7 | 0.073 ± 0.034 | -0.044 ± 0.014 | -0.011 ± 0.031 | 0.091 ± 0.044 | -0.111 ± 0.037 | -0.020 ± 0.069 | 5/5 |
| Num → LLM | round 8 | 0.088 ± 0.037 | -0.034 ± 0.069 | 0.004 ± 0.058 | 0.091 ± 0.063 | -0.137 ± 0.057 | -0.045 ± 0.075 | 5/5 |
| Num → LLM | round 9 | 0.045 ± 0.023 | -0.092 ± 0.081 | -0.044 ± 0.037 | 0.055 ± 0.026 | -0.196 ± 0.141 | -0.095 ± 0.077 | 3/5 |
| Num → LLM | round 10 | 0.072 ± 0.031 | -0.053 ± 0.056 | -0.030 ± 0.033 | 0.091 ± 0.037 | -0.116 ± 0.103 | -0.065 ± 0.074 | 5/5 |
| **Num → LLM** | **accepted mean** | **0.099 ± 0.051** | **-0.028 ± 0.051** | **0.008 ± 0.041** | **0.116 ± 0.061** | **-0.071 ± 0.120** | **0.005 ± 0.076** | — |

Cumulative direction comparisons (from θ0): `cos(T_K(θ0)−θ0, N_G(θ0)−θ0)` = full 0.080 ± 0.079, W1/E 0.084 ± 0.078; `cos(N_G(θ0)−θ0, −∇L_pool(θ0))` = 0.117 ± 0.052; `cos(T_K(θ0)−θ0, −∇L_pool(θ0))` = 0.016 ± 0.009.

### 2. Magnitude, Sparsity & Effective Rank

| Trajectory / Step | ‖Δθ‖₂ | frac changed (>1e-6) | eff rank(ΔW1/ΔE) |
|---|---|---|---|
| LLM only (per accepted round) | 2.52 ± 4.60 | 0.0159 ± 0.0392 | 1.75 ± 0.27 |
| Num → LLM (per accepted round) | 0.47 ± 0.37 | 0.0371 ± 0.0455 | 1.84 ± 1.01 |
| LLM only (cumulative T_K−θ0) | 14.33 ± 2.86 | 0.1267 ± 0.0030 | 1.96 ± 0.04 |
| Num only (cumulative N_G−θ0) | 5.38 ± 0.13 | 1.0000 ± 0.0001 | 1.48 ± 0.04 |
| Num → LLM (cumulative T_K(N_G)−N_G) | 2.77 ± 2.41 | 0.1234 ± 0.0576 | 1.83 ± 0.48 |
| LLM → Num (AdamW delta N_G(T_K)−T_K) | 4.67 ± 0.42 | 1.0000 ± 0.0001 | 2.27 ± 0.26 |

Per-hidden-unit W1/E L2 norms (mean ± SD across seeds; top-2 selected per seed on `T_K(θ0)`):

| State | Top-2 LLM units norm | Remaining units norm |
|---|---|---|
| θ0 | 0.575 ± 0.007 | 0.575 ± 0.003 |
| LLM only T_K(θ0) | 9.969 ± 2.041 | 0.575 ± 0.003 |
| Num only N_G(θ0) | 1.425 ± 0.044 | 1.352 ± 0.032 |
| LLM → Num N_G(T_K(θ0)) | 10.008 ± 2.001 | 1.266 ± 0.117 |
| Num → LLM T_K(N_G(θ0)) | 1.700 ± 0.609 | 1.638 ± 0.592 |

### 3. Lexicon-Unit Survival (`LLM → Num`: `T_K(θ0)` vs `N_G(T_K(θ0))`)

| Group | W1/E cosine similarity | W1/E norm ratio (after/before) | W2 column cosine |
|---|---|---|---|
| Top-2 largest-norm LLM units | 0.9960 ± 0.0018 | 1.005 ± 0.007 | 0.9992 ± 0.0013 |
| Remaining units | 0.4492 ± 0.0226 | 2.201 ± 0.200 | 0.8570 ± 0.0565 |

### 4. Four-Axis Budget, Iso-Round, Iso-Cost & Early-Stopped Wall-Clock Controls

#### Iso-round slices (matched K)

| K | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | Δ_s (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) | Δ_s (test) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.5812 ± 0.0749 | 0.6775 ± 0.0129 | 0.6667 ± 0.0031 | -0.0108 ± 0.0124 | 0.5743 ± 0.0699 | 0.6635 ± 0.0091 | 0.6536 ± 0.0032 | -0.0099 ± 0.0103 |
| 2 | 0.6096 ± 0.0677 | 0.6819 ± 0.0114 | 0.6644 ± 0.0052 | -0.0174 ± 0.0129 | 0.6042 ± 0.0596 | 0.6684 ± 0.0092 | 0.6555 ± 0.0038 | -0.0130 ± 0.0106 |
| 3 | 0.6360 ± 0.0153 | 0.6837 ± 0.0106 | 0.6667 ± 0.0064 | -0.0170 ± 0.0101 | 0.6315 ± 0.0170 | 0.6677 ± 0.0071 | 0.6546 ± 0.0035 | -0.0131 ± 0.0052 |
| 10 | 0.6326 ± 0.0199 | 0.6766 ± 0.0033 | 0.6679 ± 0.0065 | -0.0087 ± 0.0075 | 0.6261 ± 0.0137 | 0.6624 ± 0.0032 | 0.6521 ± 0.0046 | -0.0103 ± 0.0027 |

#### Iso-cost USD slices (step-wise latest round within budget)

| Budget | mean K_init / K_post | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) |
|---|---|---|---|---|---|---|---|
| $0.50 | 1.6 / 1.8 | 0.5812 ± 0.0750 | 0.6780 ± 0.0130 | 0.6647 ± 0.0053 | 0.5741 ± 0.0698 | 0.6633 ± 0.0090 | 0.6550 ± 0.0035 |
| $1.00 | 3.8 / 4.0 | 0.6362 ± 0.0153 | 0.6860 ± 0.0074 | 0.6681 ± 0.0039 | 0.6317 ± 0.0164 | 0.6694 ± 0.0061 | 0.6559 ± 0.0035 |

#### Early-stopped AdamW control within editing wall-clock budget (≤ 50k steps)

| Start | Criterion | Step selected | Wall s | Dev acc | Test acc |
|---|---|---|---|---|---|
| θ0 | best dev CE (early stop) | 1,080 | 0.08 | 0.6681 ± 0.0031 | 0.6516 ± 0.0032 |
| θ0 | best dev acc (early stop) | 6,190 | 0.45 | 0.6911 ± 0.0024 | 0.6494 ± 0.0035 |
| θ0 | unstopped 50k cap | 50,000 | 3.60 | 0.6511 ± 0.0042 | 0.6278 ± 0.0057 |
| N_G(θ0) | best dev CE (early stop) | 130 | 0.01 | 0.6686 ± 0.0037 | 0.6514 ± 0.0015 |
| N_G(θ0) | best dev acc (early stop) | 5,280 | 0.38 | 0.6913 ± 0.0017 | 0.6483 ± 0.0038 |
| N_G(θ0) | unstopped 50k cap | 50,000 | 3.63 | 0.6518 ± 0.0078 | 0.6266 ± 0.0074 |

Final round budgets (`K_init=10`, `K_post=10`): LLM-only = 2,560 fwd-equiv (1×), 18,791 output+thinking tok, $2.30, 180.9s; Num→LLM = 2,560 editing fwd-equiv + 192,000 AdamW fwd-equiv (3×), 18,817 output+thinking tok, $2.29, 180.9s.

### 5. Paired McNemar Test (`LLM → Num` vs `Num only` on `test`, n=1821)

| Seed | b (Num✓, LLM→Num✗) | c (Num✗, LLM→Num✓) | Net (c − b) | Exact binomial p | Continuity-corr χ² p |
|---|---|---|---|---|---|
| 0 | 49 | 72 | +23 | 0.04505 | 0.0455 |
| 1 | 62 | 81 | +19 | 0.132 | 0.1323 |
| 2 | 72 | 89 | +17 | 0.2072 | 0.2073 |
| 3 | 57 | 65 | +8 | 0.5264 | 0.5262 |
| 4 | 64 | 89 | +25 | 0.05199 | 0.05235 |
| **Pooled (5 seeds)** | **304** | **396** | **+92** | **0.0005733** | **0.0005828** |

*Note:* Pooled discordant counts sum across 5 seeds on the same 1821 test sentences. At the unique-sentence level (mean accuracy across 5 seeds), `LLM → Num` beats `Num only` on **156** sentences vs **127** worse (1538 tied; exact sign-test p = 0.09585).

## Dataset / Run: `results/pilot` (arch=`mlp`, seeds=[100, 101, 102], max replay diff=`0.00e+00`)

### 1. Direction Alignment: cos(Δθ_k, −∇L(θ_{k−1}))

| Trajectory | Round / Scope | cos w/ −∇L_fb (full) | cos w/ −∇L_pool (full) | cos w/ −∇L_dev (full) | cos w/ −∇L_fb (W1/E) | cos w/ −∇L_pool (W1/E) | cos w/ −∇L_dev (W1/E) | accepted |
|---|---|---|---|---|---|---|---|---|
| LLM only | round 1 | 0.006 ± 0.008 | 0.009 ± 0.005 | 0.009 ± 0.006 | -0.023 ± 0.078 | -0.043 ± 0.129 | -0.028 ± 0.104 | 3/3 |
| LLM only | round 2 | 0.167 ± 0.014 | 0.040 ± 0.009 | 0.028 ± 0.006 | 0.431 ± 0.033 | 0.172 ± 0.046 | 0.115 ± 0.035 | 3/3 |
| LLM only | round 3 | 0.151 ± 0.007 | 0.019 ± 0.022 | 0.005 ± 0.015 | 0.352 ± 0.035 | 0.076 ± 0.086 | 0.015 ± 0.057 | 3/3 |
| LLM only | round 4 | 0.165 ± 0.046 | -0.012 ± 0.021 | -0.017 ± 0.012 | 0.350 ± 0.070 | -0.046 ± 0.075 | -0.060 ± 0.045 | 3/3 |
| LLM only | round 5 | 0.096 ± 0.039 | -0.019 ± 0.026 | -0.024 ± 0.031 | 0.189 ± 0.068 | -0.080 ± 0.083 | -0.109 ± 0.114 | 3/3 |
| **LLM only** | **accepted mean** | **0.117 ± 0.068** | **0.007 ± 0.027** | **0.000 ± 0.024** | **0.260 ± 0.175** | **0.016 ± 0.123** | **-0.014 ± 0.103** | — |
| Num → LLM | round 1 | 0.099 ± 0.069 | 0.035 ± 0.081 | 0.033 ± 0.014 | 0.104 ± 0.073 | 0.088 ± 0.207 | 0.052 ± 0.022 | 3/3 |
| Num → LLM | round 2 | 0.096 ± 0.033 | -0.006 ± 0.008 | 0.043 ± 0.039 | 0.105 ± 0.037 | -0.014 ± 0.020 | 0.074 ± 0.065 | 3/3 |
| Num → LLM | round 3 | 0.103 ± 0.016 | -0.005 ± 0.009 | 0.007 ± 0.005 | 0.120 ± 0.026 | -0.015 ± 0.028 | 0.015 ± 0.012 | 3/3 |
| Num → LLM | round 4 | 0.068 ± 0.073 | -0.004 ± 0.031 | 0.013 ± 0.006 | 0.080 ± 0.088 | -0.011 ± 0.076 | 0.023 ± 0.009 | 3/3 |
| Num → LLM | round 5 | 0.118 ± 0.013 | -0.061 ± 0.063 | 0.022 ± 0.006 | 0.137 ± 0.026 | -0.173 ± 0.181 | 0.038 ± 0.000 | 2/3 |
| **Num → LLM** | **accepted mean** | **0.095 ± 0.045** | **-0.004 ± 0.048** | **0.024 ± 0.022** | **0.107 ± 0.052** | **-0.015 ± 0.128** | **0.040 ± 0.036** | — |

Cumulative direction comparisons (from θ0): `cos(T_K(θ0)−θ0, N_G(θ0)−θ0)` = full -0.005 ± 0.159, W1/E -0.004 ± 0.147; `cos(N_G(θ0)−θ0, −∇L_pool(θ0))` = 0.062 ± 0.018; `cos(T_K(θ0)−θ0, −∇L_pool(θ0))` = 0.009 ± 0.004.

### 2. Magnitude, Sparsity & Effective Rank

| Trajectory / Step | ‖Δθ‖₂ | frac changed (>1e-6) | eff rank(ΔW1/ΔE) |
|---|---|---|---|
| LLM only (per accepted round) | 3.66 ± 5.55 | 0.0265 ± 0.0511 | 1.72 ± 0.27 |
| Num → LLM (per accepted round) | 0.69 ± 0.50 | 0.0222 ± 0.0193 | 2.49 ± 1.27 |
| LLM only (cumulative T_K−θ0) | 13.82 ± 1.63 | 0.1253 ± 0.0001 | 1.95 ± 0.02 |
| Num only (cumulative N_G−θ0) | 5.38 ± 0.01 | 1.0000 ± 0.0000 | 1.54 ± 0.12 |
| Num → LLM (cumulative T_K(N_G)−N_G) | 1.82 ± 0.67 | 0.0851 ± 0.0694 | 2.60 ± 0.76 |
| LLM → Num (AdamW delta N_G(T_K)−T_K) | 4.62 ± 0.12 | 0.9998 ± 0.0002 | 2.51 ± 0.33 |

Per-hidden-unit W1/E L2 norms (mean ± SD across seeds; top-2 selected per seed on `T_K(θ0)`):

| State | Top-2 LLM units norm | Remaining units norm |
|---|---|---|
| θ0 | 0.585 ± 0.006 | 0.574 ± 0.002 |
| LLM only T_K(θ0) | 9.523 ± 1.158 | 0.574 ± 0.002 |
| Num only N_G(θ0) | 1.300 ± 0.193 | 1.366 ± 0.020 |
| LLM → Num N_G(T_K(θ0)) | 9.466 ± 1.166 | 1.250 ± 0.012 |
| Num → LLM T_K(N_G(θ0)) | 1.331 ± 0.186 | 1.458 ± 0.109 |

### 3. Lexicon-Unit Survival (`LLM → Num`: `T_K(θ0)` vs `N_G(T_K(θ0))`)

| Group | W1/E cosine similarity | W1/E norm ratio (after/before) | W2 column cosine |
|---|---|---|---|
| Top-2 largest-norm LLM units | 0.9957 ± 0.0013 | 0.994 ± 0.008 | 1.0000 ± 0.0000 |
| Remaining units | 0.4638 ± 0.0199 | 2.177 ± 0.015 | 0.8085 ± 0.0192 |

### 4. Four-Axis Budget, Iso-Round, Iso-Cost & Early-Stopped Wall-Clock Controls

#### Iso-round slices (matched K)

| K | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | Δ_s (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) | Δ_s (test) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.6388 ± 0.0064 | 0.6827 ± 0.0073 | 0.6709 ± 0.0053 | -0.0119 ± 0.0098 | 0.6374 ± 0.0055 | 0.6758 ± 0.0046 | 0.6506 ± 0.0014 | -0.0253 ± 0.0038 |
| 2 | 0.6422 ± 0.0030 | 0.6820 ± 0.0063 | 0.6713 ± 0.0063 | -0.0107 ± 0.0024 | 0.6432 ± 0.0052 | 0.6705 ± 0.0080 | 0.6495 ± 0.0022 | -0.0211 ± 0.0094 |
| 3 | 0.6426 ± 0.0033 | 0.6785 ± 0.0134 | 0.6739 ± 0.0067 | -0.0046 ± 0.0195 | 0.6414 ± 0.0059 | 0.6698 ± 0.0047 | 0.6506 ± 0.0035 | -0.0192 ± 0.0024 |
| 5 | 0.6334 ± 0.0095 | 0.6732 ± 0.0143 | 0.6728 ± 0.0057 | -0.0004 ± 0.0199 | 0.6335 ± 0.0091 | 0.6659 ± 0.0088 | 0.6495 ± 0.0055 | -0.0165 ± 0.0063 |

#### Iso-cost USD slices (step-wise latest round within budget)

| Budget | mean K_init / K_post | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) |
|---|---|---|---|---|---|---|---|
| $0.50 | 2.0 / 1.3 | 0.6422 ± 0.0030 | 0.6820 ± 0.0063 | 0.6716 ± 0.0057 | 0.6432 ± 0.0052 | 0.6705 ± 0.0080 | 0.6500 ± 0.0016 |
| $1.00 | 4.0 / 4.0 | 0.6414 ± 0.0046 | 0.6781 ± 0.0122 | 0.6732 ± 0.0060 | 0.6388 ± 0.0070 | 0.6703 ± 0.0059 | 0.6493 ± 0.0052 |

#### Early-stopped AdamW control within editing wall-clock budget (≤ 50k steps)

| Start | Criterion | Step selected | Wall s | Dev acc | Test acc |
|---|---|---|---|---|---|
| θ0 | best dev CE (early stop) | 1,117 | 0.08 | 0.6693 ± 0.0007 | 0.6493 ± 0.0008 |
| θ0 | best dev acc (early stop) | 3,633 | 0.26 | 0.6835 ± 0.0087 | 0.6469 ± 0.0077 |
| θ0 | unstopped 50k cap | 50,000 | 3.66 | 0.6541 ± 0.0167 | 0.6335 ± 0.0039 |
| N_G(θ0) | best dev CE (early stop) | 100 | 0.01 | 0.6701 ± 0.0007 | 0.6507 ± 0.0011 |
| N_G(θ0) | best dev acc (early stop) | 4,183 | 0.30 | 0.6835 ± 0.0094 | 0.6412 ± 0.0041 |
| N_G(θ0) | unstopped 50k cap | 50,000 | 3.63 | 0.6533 ± 0.0173 | 0.6304 ± 0.0056 |

Final round budgets (`K_init=5`, `K_post=5`): LLM-only = 1,280 fwd-equiv (1×), 9,902 output+thinking tok, $1.15, 95.2s; Num→LLM = 1,280 editing fwd-equiv + 192,000 AdamW fwd-equiv (3×), 12,565 output+thinking tok, $1.20, 118.1s.

### 5. Paired McNemar Test (`LLM → Num` vs `Num only` on `test`, n=1821)

| Seed | b (Num✓, LLM→Num✗) | c (Num✗, LLM→Num✓) | Net (c − b) | Exact binomial p | Continuity-corr χ² p |
|---|---|---|---|---|---|
| 100 | 84 | 113 | +29 | 0.04578 | 0.04605 |
| 101 | 78 | 91 | +13 | 0.356 | 0.356 |
| 102 | 150 | 196 | +46 | 0.01543 | 0.01555 |
| **Pooled (3 seeds)** | **312** | **400** | **+88** | **0.001098** | **0.001112** |

*Note:* Pooled discordant counts sum across 3 seeds on the same 1821 test sentences. At the unique-sentence level (mean accuracy across 3 seeds), `LLM → Num` beats `Num only` on **248** sentences vs **205** worse (1368 tied; exact sign-test p = 0.04834).

## Dataset / Run: `results/ext_tools_calc` (arch=`mlp`, seeds=[100, 101, 102], max replay diff=`0.00e+00`)

### 1. Direction Alignment: cos(Δθ_k, −∇L(θ_{k−1}))

| Trajectory | Round / Scope | cos w/ −∇L_fb (full) | cos w/ −∇L_pool (full) | cos w/ −∇L_dev (full) | cos w/ −∇L_fb (W1/E) | cos w/ −∇L_pool (W1/E) | cos w/ −∇L_dev (W1/E) | accepted |
|---|---|---|---|---|---|---|---|---|
| LLM only | round 1 | 0.015 ± 0.021 | 0.012 ± 0.014 | 0.012 ± 0.019 | 0.026 ± 0.073 | 0.026 ± 0.101 | 0.027 ± 0.103 | 3/3 |
| LLM only | round 2 | 0.128 ± 0.083 | 0.041 ± 0.016 | 0.036 ± 0.023 | 0.264 ± 0.133 | 0.126 ± 0.061 | 0.098 ± 0.034 | 3/3 |
| LLM only | round 3 | 0.189 ± 0.055 | 0.014 ± 0.025 | 0.004 ± 0.021 | 0.339 ± 0.041 | 0.043 ± 0.058 | 0.010 ± 0.053 | 3/3 |
| LLM only | round 4 | 0.172 ± 0.037 | -0.012 ± 0.014 | -0.039 ± 0.025 | 0.308 ± 0.095 | -0.023 ± 0.031 | -0.096 ± 0.057 | 3/3 |
| LLM only | round 5 | 0.180 ± 0.033 | -0.060 ± 0.031 | -0.099 ± 0.028 | 0.307 ± 0.034 | -0.123 ± 0.058 | -0.229 ± 0.095 | 3/3 |
| **LLM only** | **accepted mean** | **0.137 ± 0.079** | **-0.001 ± 0.040** | **-0.017 ± 0.053** | **0.249 ± 0.137** | **0.010 ± 0.101** | **-0.038 ± 0.133** | — |
| Num → LLM | round 1 | 0.047 ± 0.046 | 0.018 ± 0.045 | 0.009 ± 0.013 | 0.050 ± 0.048 | 0.045 ± 0.115 | 0.014 ± 0.020 | 3/3 |
| Num → LLM | round 2 | 0.106 ± 0.079 | 0.006 ± 0.034 | 0.014 ± 0.015 | 0.115 ± 0.086 | 0.015 ± 0.088 | 0.023 ± 0.026 | 3/3 |
| Num → LLM | round 3 | 0.097 ± 0.064 | -0.003 ± 0.036 | 0.036 ± 0.020 | 0.107 ± 0.070 | -0.007 ± 0.088 | 0.057 ± 0.031 | 3/3 |
| Num → LLM | round 4 | 0.070 ± 0.058 | -0.011 ± 0.016 | 0.019 ± 0.057 | 0.081 ± 0.066 | -0.030 ± 0.044 | 0.031 ± 0.092 | 3/3 |
| Num → LLM | round 5 | 0.107 ± 0.083 | -0.029 ± 0.048 | 0.029 ± 0.020 | 0.125 ± 0.095 | -0.075 ± 0.127 | 0.050 ± 0.032 | 3/3 |
| **Num → LLM** | **accepted mean** | **0.086 ± 0.062** | **-0.004 ± 0.036** | **0.022 ± 0.027** | **0.096 ± 0.069** | **-0.011 ± 0.092** | **0.035 ± 0.044** | — |

Cumulative direction comparisons (from θ0): `cos(T_K(θ0)−θ0, N_G(θ0)−θ0)` = full 0.015 ± 0.158, W1/E 0.018 ± 0.149; `cos(N_G(θ0)−θ0, −∇L_pool(θ0))` = 0.062 ± 0.018; `cos(T_K(θ0)−θ0, −∇L_pool(θ0))` = 0.012 ± 0.014.

### 2. Magnitude, Sparsity & Effective Rank

| Trajectory / Step | ‖Δθ‖₂ | frac changed (>1e-6) | eff rank(ΔW1/ΔE) |
|---|---|---|---|
| LLM only (per accepted round) | 3.33 ± 4.89 | 0.0271 ± 0.0509 | 1.77 ± 0.26 |
| Num → LLM (per accepted round) | 0.70 ± 0.60 | 0.0097 ± 0.0053 | 1.71 ± 0.45 |
| LLM only (cumulative T_K−θ0) | 12.08 ± 2.17 | 0.1253 ± 0.0001 | 1.97 ± 0.00 |
| Num only (cumulative N_G−θ0) | 5.38 ± 0.01 | 1.0000 ± 0.0000 | 1.54 ± 0.12 |
| Num → LLM (cumulative T_K(N_G)−N_G) | 1.88 ± 1.18 | 0.0381 ± 0.0131 | 2.78 ± 1.79 |
| LLM → Num (AdamW delta N_G(T_K)−T_K) | 4.49 ± 0.07 | 1.0000 ± 0.0000 | 2.58 ± 0.56 |

Per-hidden-unit W1/E L2 norms (mean ± SD across seeds; top-2 selected per seed on `T_K(θ0)`):

| State | Top-2 LLM units norm | Remaining units norm |
|---|---|---|
| θ0 | 0.579 ± 0.011 | 0.575 ± 0.003 |
| LLM only T_K(θ0) | 8.374 ± 1.542 | 0.575 ± 0.003 |
| Num only N_G(θ0) | 1.388 ± 0.067 | 1.354 ± 0.022 |
| LLM → Num N_G(T_K(θ0)) | 8.397 ± 1.526 | 1.221 ± 0.021 |
| Num → LLM T_K(N_G(θ0)) | 1.389 ± 0.060 | 1.442 ± 0.126 |

### 3. Lexicon-Unit Survival (`LLM → Num`: `T_K(θ0)` vs `N_G(T_K(θ0))`)

| Group | W1/E cosine similarity | W1/E norm ratio (after/before) | W2 column cosine |
|---|---|---|---|
| Top-2 largest-norm LLM units | 0.9947 ± 0.0018 | 1.003 ± 0.003 | 1.0000 ± 0.0000 |
| Remaining units | 0.4727 ± 0.0079 | 2.125 ± 0.046 | 0.8086 ± 0.0598 |

### 4. Four-Axis Budget, Iso-Round, Iso-Cost & Early-Stopped Wall-Clock Controls

#### Iso-round slices (matched K)

| K | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | Δ_s (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) | Δ_s (test) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.6514 ± 0.0203 | 0.6957 ± 0.0065 | 0.6724 ± 0.0026 | -0.0233 ± 0.0040 | 0.6414 ± 0.0110 | 0.6775 ± 0.0003 | 0.6507 ± 0.0031 | -0.0267 ± 0.0028 |
| 2 | 0.6510 ± 0.0145 | 0.6915 ± 0.0041 | 0.6743 ± 0.0023 | -0.0172 ± 0.0030 | 0.6431 ± 0.0107 | 0.6760 ± 0.0011 | 0.6515 ± 0.0028 | -0.0245 ± 0.0025 |
| 3 | 0.6510 ± 0.0161 | 0.6881 ± 0.0023 | 0.6747 ± 0.0007 | -0.0134 ± 0.0029 | 0.6425 ± 0.0086 | 0.6753 ± 0.0026 | 0.6522 ± 0.0014 | -0.0231 ± 0.0040 |
| 5 | 0.6495 ± 0.0178 | 0.6804 ± 0.0048 | 0.6747 ± 0.0007 | -0.0057 ± 0.0041 | 0.6401 ± 0.0030 | 0.6670 ± 0.0088 | 0.6515 ± 0.0008 | -0.0156 ± 0.0096 |

#### Iso-cost USD slices (step-wise latest round within budget)

| Budget | mean K_init / K_post | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) |
|---|---|---|---|---|---|---|---|
| $0.50 | 1.3 / 1.0 | 0.6483 ± 0.0155 | 0.6923 ± 0.0018 | 0.6724 ± 0.0026 | 0.6418 ± 0.0117 | 0.6773 ± 0.0003 | 0.6507 ± 0.0031 |
| $1.00 | 2.3 / 3.0 | 0.6495 ± 0.0148 | 0.6873 ± 0.0095 | 0.6747 ± 0.0007 | 0.6399 ± 0.0066 | 0.6711 ± 0.0100 | 0.6522 ± 0.0014 |

#### Early-stopped AdamW control within editing wall-clock budget (≤ 50k steps)

| Start | Criterion | Step selected | Wall s | Dev acc | Test acc |
|---|---|---|---|---|---|
| θ0 | best dev CE (early stop) | 1,117 | 0.08 | 0.6693 ± 0.0007 | 0.6493 ± 0.0008 |
| θ0 | best dev acc (early stop) | 3,633 | 0.26 | 0.6835 ± 0.0087 | 0.6469 ± 0.0077 |
| θ0 | unstopped 50k cap | 50,000 | 3.61 | 0.6541 ± 0.0167 | 0.6335 ± 0.0039 |
| N_G(θ0) | best dev CE (early stop) | 100 | 0.01 | 0.6701 ± 0.0007 | 0.6507 ± 0.0011 |
| N_G(θ0) | best dev acc (early stop) | 4,183 | 0.30 | 0.6835 ± 0.0094 | 0.6412 ± 0.0041 |
| N_G(θ0) | unstopped 50k cap | 50,000 | 3.61 | 0.6533 ± 0.0173 | 0.6304 ± 0.0056 |

Final round budgets (`K_init=5`, `K_post=5`): LLM-only = 1,280 fwd-equiv (1×), 11,936 output+thinking tok, $1.52, 755.6s; Num→LLM = 1,280 editing fwd-equiv + 192,000 AdamW fwd-equiv (3×), 15,069 output+thinking tok, $1.45, 1178.9s.

### 5. Paired McNemar Test (`LLM → Num` vs `Num only` on `test`, n=1821)

| Seed | b (Num✓, LLM→Num✗) | c (Num✗, LLM→Num✓) | Net (c − b) | Exact binomial p | Continuity-corr χ² p |
|---|---|---|---|---|---|
| 100 | 138 | 184 | +46 | 0.01203 | 0.01215 |
| 101 | 74 | 90 | +16 | 0.2414 | 0.2415 |
| 102 | 77 | 109 | +32 | 0.02277 | 0.02302 |
| **Pooled (3 seeds)** | **289** | **383** | **+94** | **0.0003271** | **0.0003338** |

*Note:* Pooled discordant counts sum across 3 seeds on the same 1821 test sentences. At the unique-sentence level (mean accuracy across 3 seeds), `LLM → Num` beats `Num only` on **241** sentences vs **191** worse (1389 tied; exact sign-test p = 0.01829).

## Dataset / Run: `results/ext_tools_calcdot` (arch=`mlp`, seeds=[100, 101, 102], max replay diff=`0.00e+00`)

### 1. Direction Alignment: cos(Δθ_k, −∇L(θ_{k−1}))

| Trajectory | Round / Scope | cos w/ −∇L_fb (full) | cos w/ −∇L_pool (full) | cos w/ −∇L_dev (full) | cos w/ −∇L_fb (W1/E) | cos w/ −∇L_pool (W1/E) | cos w/ −∇L_dev (W1/E) | accepted |
|---|---|---|---|---|---|---|---|---|
| LLM only | round 1 | 0.017 ± 0.018 | 0.019 ± 0.012 | 0.021 ± 0.015 | -0.001 ± 0.102 | 0.004 ± 0.178 | 0.013 ± 0.143 | 3/3 |
| LLM only | round 2 | 0.145 ± 0.046 | 0.039 ± 0.001 | 0.026 ± 0.014 | 0.345 ± 0.077 | 0.157 ± 0.026 | 0.101 ± 0.063 | 3/3 |
| LLM only | round 3 | 0.168 ± 0.070 | -0.012 ± 0.022 | -0.020 ± 0.008 | 0.332 ± 0.165 | -0.031 ± 0.069 | -0.066 ± 0.031 | 3/3 |
| LLM only | round 4 | 0.142 ± 0.047 | -0.045 ± 0.032 | -0.069 ± 0.060 | 0.267 ± 0.115 | -0.123 ± 0.073 | -0.186 ± 0.140 | 3/3 |
| LLM only | round 5 | 0.129 ± 0.008 | 0.003 ± 0.010 | -0.026 ± 0.034 | 0.266 ± 0.057 | 0.027 ± 0.065 | -0.055 ± 0.103 | 3/3 |
| **LLM only** | **accepted mean** | **0.120 ± 0.066** | **0.001 ± 0.033** | **-0.014 ± 0.045** | **0.242 ± 0.160** | **0.007 ± 0.125** | **-0.039 ± 0.132** | — |
| Num → LLM | round 1 | 0.166 ± 0.121 | 0.282 ± 0.283 | 0.028 ± 0.027 | 0.095 ± 0.057 | -0.021 ± 0.012 | -0.012 ± 0.025 | 3/3 |
| Num → LLM | round 2 | 0.097 ± 0.053 | -0.014 ± 0.006 | 0.022 ± 0.022 | 0.103 ± 0.056 | -0.031 ± 0.018 | 0.037 ± 0.038 | 3/3 |
| Num → LLM | round 3 | 0.159 ± 0.045 | -0.033 ± 0.024 | 0.038 ± 0.002 | 0.175 ± 0.052 | -0.073 ± 0.052 | 0.069 ± 0.005 | 3/3 |
| Num → LLM | round 4 | 0.079 ± 0.025 | -0.023 ± 0.019 | 0.017 ± 0.011 | 0.089 ± 0.027 | -0.054 ± 0.047 | 0.032 ± 0.021 | 3/3 |
| Num → LLM | round 5 | 0.072 ± 0.042 | 0.019 ± 0.044 | 0.032 ± 0.072 | 0.060 ± 0.041 | -0.016 ± 0.012 | -0.010 ± 0.015 | 3/3 |
| **Num → LLM** | **accepted mean** | **0.115 ± 0.069** | **0.046 ± 0.165** | **0.027 ± 0.031** | **0.104 ± 0.057** | **-0.039 ± 0.036** | **0.023 ± 0.037** | — |

Cumulative direction comparisons (from θ0): `cos(T_K(θ0)−θ0, N_G(θ0)−θ0)` = full 0.104 ± 0.111, W1/E 0.100 ± 0.111; `cos(N_G(θ0)−θ0, −∇L_pool(θ0))` = 0.062 ± 0.018; `cos(T_K(θ0)−θ0, −∇L_pool(θ0))` = 0.021 ± 0.012.

### 2. Magnitude, Sparsity & Effective Rank

| Trajectory / Step | ‖Δθ‖₂ | frac changed (>1e-6) | eff rank(ΔW1/ΔE) |
|---|---|---|---|
| LLM only (per accepted round) | 3.50 ± 5.11 | 0.0268 ± 0.0510 | 1.60 ± 0.38 |
| Num → LLM (per accepted round) | 0.50 ± 0.25 | 0.0126 ± 0.0112 | 2.06 ± 0.78 |
| LLM only (cumulative T_K−θ0) | 12.40 ± 2.27 | 0.1253 ± 0.0001 | 1.96 ± 0.03 |
| Num only (cumulative N_G−θ0) | 5.38 ± 0.01 | 1.0000 ± 0.0000 | 1.54 ± 0.12 |
| Num → LLM (cumulative T_K(N_G)−N_G) | 1.37 ± 0.36 | 0.0461 ± 0.0375 | 3.05 ± 0.87 |
| LLM → Num (AdamW delta N_G(T_K)−T_K) | 4.60 ± 0.03 | 0.9997 ± 0.0001 | 2.61 ± 0.48 |

Per-hidden-unit W1/E L2 norms (mean ± SD across seeds; top-2 selected per seed on `T_K(θ0)`):

| State | Top-2 LLM units norm | Remaining units norm |
|---|---|---|
| θ0 | 0.571 ± 0.017 | 0.576 ± 0.002 |
| LLM only T_K(θ0) | 8.555 ± 1.649 | 0.576 ± 0.002 |
| Num only N_G(θ0) | 1.257 ± 0.135 | 1.372 ± 0.031 |
| LLM → Num N_G(T_K(θ0)) | 8.552 ± 1.579 | 1.246 ± 0.016 |
| Num → LLM T_K(N_G(θ0)) | 1.253 ± 0.142 | 1.388 ± 0.017 |

### 3. Lexicon-Unit Survival (`LLM → Num`: `T_K(θ0)` vs `N_G(T_K(θ0))`)

| Group | W1/E cosine similarity | W1/E norm ratio (after/before) | W2 column cosine |
|---|---|---|---|
| Top-2 largest-norm LLM units | 0.9947 ± 0.0016 | 1.001 ± 0.008 | 1.0000 ± 0.0000 |
| Remaining units | 0.4662 ± 0.0039 | 2.163 ± 0.029 | 0.8128 ± 0.0390 |

### 4. Four-Axis Budget, Iso-Round, Iso-Cost & Early-Stopped Wall-Clock Controls

#### Iso-round slices (matched K)

| K | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | Δ_s (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) | Δ_s (test) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.6498 ± 0.0058 | 0.6881 ± 0.0120 | 0.6716 ± 0.0024 | -0.0164 ± 0.0143 | 0.6465 ± 0.0045 | 0.6758 ± 0.0027 | 0.6491 ± 0.0011 | -0.0267 ± 0.0028 |
| 2 | 0.6472 ± 0.0081 | 0.6911 ± 0.0116 | 0.6735 ± 0.0026 | -0.0176 ± 0.0142 | 0.6429 ± 0.0085 | 0.6744 ± 0.0058 | 0.6520 ± 0.0011 | -0.0223 ± 0.0048 |
| 3 | 0.6441 ± 0.0093 | 0.6911 ± 0.0119 | 0.6762 ± 0.0037 | -0.0149 ± 0.0139 | 0.6409 ± 0.0069 | 0.6734 ± 0.0089 | 0.6524 ± 0.0015 | -0.0211 ± 0.0076 |
| 5 | 0.6407 ± 0.0118 | 0.6827 ± 0.0096 | 0.6797 ± 0.0088 | -0.0031 ± 0.0037 | 0.6401 ± 0.0049 | 0.6637 ± 0.0082 | 0.6560 ± 0.0082 | -0.0077 ± 0.0040 |

#### Iso-cost USD slices (step-wise latest round within budget)

| Budget | mean K_init / K_post | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) |
|---|---|---|---|---|---|---|---|
| $0.50 | 1.0 / 1.0 | 0.6498 ± 0.0058 | 0.6881 ± 0.0120 | 0.6716 ± 0.0024 | 0.6465 ± 0.0045 | 0.6758 ± 0.0027 | 0.6491 ± 0.0011 |
| $1.00 | 3.7 / 3.0 | 0.6414 ± 0.0123 | 0.6907 ± 0.0083 | 0.6762 ± 0.0037 | 0.6403 ± 0.0073 | 0.6716 ± 0.0104 | 0.6524 ± 0.0015 |

#### Early-stopped AdamW control within editing wall-clock budget (≤ 50k steps)

| Start | Criterion | Step selected | Wall s | Dev acc | Test acc |
|---|---|---|---|---|---|
| θ0 | best dev CE (early stop) | 1,117 | 0.08 | 0.6693 ± 0.0007 | 0.6493 ± 0.0008 |
| θ0 | best dev acc (early stop) | 3,633 | 0.26 | 0.6835 ± 0.0087 | 0.6469 ± 0.0077 |
| θ0 | unstopped 50k cap | 50,000 | 3.61 | 0.6541 ± 0.0167 | 0.6335 ± 0.0039 |
| N_G(θ0) | best dev CE (early stop) | 100 | 0.01 | 0.6701 ± 0.0007 | 0.6507 ± 0.0011 |
| N_G(θ0) | best dev acc (early stop) | 4,183 | 0.30 | 0.6835 ± 0.0094 | 0.6412 ± 0.0041 |
| N_G(θ0) | unstopped 50k cap | 50,000 | 3.62 | 0.6533 ± 0.0173 | 0.6304 ± 0.0056 |

Final round budgets (`K_init=5`, `K_post=5`): LLM-only = 1,280 fwd-equiv (1×), 12,587 output+thinking tok, $1.22, 123.2s; Num→LLM = 1,280 editing fwd-equiv + 192,000 AdamW fwd-equiv (3×), 15,099 output+thinking tok, $1.35, 143.6s.

### 5. Paired McNemar Test (`LLM → Num` vs `Num only` on `test`, n=1821)

| Seed | b (Num✓, LLM→Num✗) | c (Num✗, LLM→Num✓) | Net (c − b) | Exact binomial p | Continuity-corr χ² p |
|---|---|---|---|---|---|
| 100 | 60 | 83 | +23 | 0.06543 | 0.06581 |
| 101 | 87 | 98 | +11 | 0.4623 | 0.4622 |
| 102 | 151 | 193 | +42 | 0.02692 | 0.02707 |
| **Pooled (3 seeds)** | **298** | **374** | **+76** | **0.003781** | **0.003814** |

*Note:* Pooled discordant counts sum across 3 seeds on the same 1821 test sentences. At the unique-sentence level (mean accuracy across 3 seeds), `LLM → Num` beats `Num only` on **244** sentences vs **198** worse (1379 tied; exact sign-test p = 0.0322).

## Dataset / Run: `results/ext_tools_numpy` (arch=`mlp`, seeds=[100, 101, 102], max replay diff=`0.00e+00`)

### 1. Direction Alignment: cos(Δθ_k, −∇L(θ_{k−1}))

| Trajectory | Round / Scope | cos w/ −∇L_fb (full) | cos w/ −∇L_pool (full) | cos w/ −∇L_dev (full) | cos w/ −∇L_fb (W1/E) | cos w/ −∇L_pool (W1/E) | cos w/ −∇L_dev (W1/E) | accepted |
|---|---|---|---|---|---|---|---|---|
| LLM only | round 1 | 0.013 ± 0.014 | 0.010 ± 0.008 | 0.011 ± 0.009 | 0.027 ± 0.057 | 0.021 ± 0.060 | 0.017 ± 0.051 | 3/3 |
| LLM only | round 2 | 0.133 ± 0.092 | 0.048 ± 0.013 | 0.038 ± 0.018 | 0.306 ± 0.171 | 0.181 ± 0.074 | 0.140 ± 0.110 | 3/3 |
| LLM only | round 3 | 0.173 ± 0.012 | 0.024 ± 0.014 | -0.009 ± 0.023 | 0.351 ± 0.073 | 0.074 ± 0.048 | -0.021 ± 0.054 | 3/3 |
| LLM only | round 4 | 0.138 ± 0.045 | 0.007 ± 0.026 | -0.019 ± 0.028 | 0.241 ± 0.068 | 0.011 ± 0.065 | -0.054 ± 0.073 | 3/3 |
| LLM only | round 5 | 0.146 ± 0.080 | 0.000 ± 0.011 | -0.039 ± 0.047 | 0.234 ± 0.107 | 0.002 ± 0.024 | -0.076 ± 0.090 | 3/3 |
| **LLM only** | **accepted mean** | **0.121 ± 0.076** | **0.018 ± 0.022** | **-0.004 ± 0.036** | **0.232 ± 0.145** | **0.058 ± 0.084** | **0.001 ± 0.103** | — |
| Num → LLM | round 1 | 0.154 ± 0.055 | 0.182 ± 0.315 | 0.041 ± 0.010 | 0.106 ± 0.063 | -0.004 ± 0.036 | 0.044 ± 0.031 | 3/3 |
| Num → LLM | round 2 | 0.179 ± 0.068 | 0.124 ± 0.230 | 0.019 ± 0.013 | 0.186 ± 0.057 | -0.004 ± 0.033 | 0.080 ± 0.087 | 3/3 |
| Num → LLM | round 3 | 0.158 ± 0.086 | -0.023 ± 0.010 | 0.031 ± 0.022 | 0.179 ± 0.097 | -0.053 ± 0.024 | 0.057 ± 0.041 | 3/3 |
| Num → LLM | round 4 | 0.141 ± 0.022 | -0.031 ± 0.014 | 0.015 ± 0.044 | 0.162 ± 0.022 | -0.076 ± 0.032 | 0.023 ± 0.073 | 3/3 |
| Num → LLM | round 5 | 0.113 ± 0.053 | -0.043 ± 0.045 | 0.032 ± 0.030 | 0.131 ± 0.057 | -0.117 ± 0.129 | 0.056 ± 0.048 | 3/3 |
| **Num → LLM** | **accepted mean** | **0.149 ± 0.056** | **0.042 ± 0.177** | **0.028 ± 0.025** | **0.153 ± 0.062** | **-0.051 ± 0.070** | **0.052 ± 0.054** | — |

Cumulative direction comparisons (from θ0): `cos(T_K(θ0)−θ0, N_G(θ0)−θ0)` = full -0.080 ± 0.111, W1/E -0.071 ± 0.111; `cos(N_G(θ0)−θ0, −∇L_pool(θ0))` = 0.062 ± 0.018; `cos(T_K(θ0)−θ0, −∇L_pool(θ0))` = 0.011 ± 0.007.

### 2. Magnitude, Sparsity & Effective Rank

| Trajectory / Step | ‖Δθ‖₂ | frac changed (>1e-6) | eff rank(ΔW1/ΔE) |
|---|---|---|---|
| LLM only (per accepted round) | 3.99 ± 5.77 | 0.0268 ± 0.0510 | 1.58 ± 0.37 |
| Num → LLM (per accepted round) | 0.45 ± 0.34 | 0.0193 ± 0.0074 | 1.80 ± 0.94 |
| LLM only (cumulative T_K−θ0) | 13.17 ± 2.15 | 0.1253 ± 0.0001 | 1.94 ± 0.03 |
| Num only (cumulative N_G−θ0) | 5.38 ± 0.01 | 1.0000 ± 0.0000 | 1.54 ± 0.12 |
| Num → LLM (cumulative T_K(N_G)−N_G) | 1.28 ± 0.43 | 0.0772 ± 0.0278 | 1.76 ± 0.90 |
| LLM → Num (AdamW delta N_G(T_K)−T_K) | 4.47 ± 0.14 | 0.9998 ± 0.0003 | 2.72 ± 0.76 |

Per-hidden-unit W1/E L2 norms (mean ± SD across seeds; top-2 selected per seed on `T_K(θ0)`):

| State | Top-2 LLM units norm | Remaining units norm |
|---|---|---|
| θ0 | 0.575 ± 0.010 | 0.576 ± 0.002 |
| LLM only T_K(θ0) | 9.094 ± 1.560 | 0.576 ± 0.002 |
| Num only N_G(θ0) | 1.439 ± 0.077 | 1.347 ± 0.015 |
| LLM → Num N_G(T_K(θ0)) | 9.065 ± 1.497 | 1.225 ± 0.038 |
| Num → LLM T_K(N_G(θ0)) | 1.451 ± 0.054 | 1.357 ± 0.043 |

### 3. Lexicon-Unit Survival (`LLM → Num`: `T_K(θ0)` vs `N_G(T_K(θ0))`)

| Group | W1/E cosine similarity | W1/E norm ratio (after/before) | W2 column cosine |
|---|---|---|---|
| Top-2 largest-norm LLM units | 0.9955 ± 0.0012 | 0.998 ± 0.006 | 1.0000 ± 0.0000 |
| Remaining units | 0.4838 ± 0.0143 | 2.129 ± 0.077 | 0.8173 ± 0.0537 |

### 4. Four-Axis Budget, Iso-Round, Iso-Cost & Early-Stopped Wall-Clock Controls

#### Iso-round slices (matched K)

| K | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | Δ_s (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) | Δ_s (test) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.6487 ± 0.0428 | 0.6915 ± 0.0102 | 0.6716 ± 0.0037 | -0.0199 ± 0.0139 | 0.6496 ± 0.0205 | 0.6784 ± 0.0071 | 0.6509 ± 0.0026 | -0.0275 ± 0.0063 |
| 2 | 0.6514 ± 0.0380 | 0.6957 ± 0.0070 | 0.6724 ± 0.0043 | -0.0233 ± 0.0104 | 0.6458 ± 0.0238 | 0.6766 ± 0.0022 | 0.6517 ± 0.0043 | -0.0249 ± 0.0060 |
| 3 | 0.6521 ± 0.0390 | 0.6923 ± 0.0106 | 0.6724 ± 0.0035 | -0.0199 ± 0.0134 | 0.6443 ± 0.0249 | 0.6744 ± 0.0034 | 0.6496 ± 0.0067 | -0.0247 ± 0.0091 |
| 5 | 0.6479 ± 0.0289 | 0.6923 ± 0.0098 | 0.6724 ± 0.0035 | -0.0199 ± 0.0129 | 0.6416 ± 0.0220 | 0.6734 ± 0.0018 | 0.6509 ± 0.0073 | -0.0225 ± 0.0090 |

#### Iso-cost USD slices (step-wise latest round within budget)

| Budget | mean K_init / K_post | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) |
|---|---|---|---|---|---|---|---|
| $0.50 | 1.0 / 1.0 | 0.6487 ± 0.0428 | 0.6915 ± 0.0102 | 0.6716 ± 0.0037 | 0.6496 ± 0.0205 | 0.6784 ± 0.0071 | 0.6509 ± 0.0026 |
| $1.00 | 3.0 / 3.0 | 0.6521 ± 0.0390 | 0.6923 ± 0.0106 | 0.6724 ± 0.0035 | 0.6443 ± 0.0249 | 0.6744 ± 0.0034 | 0.6496 ± 0.0067 |

#### Early-stopped AdamW control within editing wall-clock budget (≤ 50k steps)

| Start | Criterion | Step selected | Wall s | Dev acc | Test acc |
|---|---|---|---|---|---|
| θ0 | best dev CE (early stop) | 1,117 | 0.08 | 0.6693 ± 0.0007 | 0.6493 ± 0.0008 |
| θ0 | best dev acc (early stop) | 3,633 | 0.26 | 0.6835 ± 0.0087 | 0.6469 ± 0.0077 |
| θ0 | unstopped 50k cap | 50,000 | 3.63 | 0.6541 ± 0.0167 | 0.6335 ± 0.0039 |
| N_G(θ0) | best dev CE (early stop) | 100 | 0.01 | 0.6701 ± 0.0007 | 0.6507 ± 0.0011 |
| N_G(θ0) | best dev acc (early stop) | 4,183 | 0.31 | 0.6835 ± 0.0094 | 0.6412 ± 0.0041 |
| N_G(θ0) | unstopped 50k cap | 50,000 | 3.69 | 0.6533 ± 0.0173 | 0.6304 ± 0.0056 |

Final round budgets (`K_init=5`, `K_post=5`): LLM-only = 1,445 fwd-equiv (1×), 14,940 output+thinking tok, $1.41, 548.5s; Num→LLM = 1,552 editing fwd-equiv + 192,000 AdamW fwd-equiv (3×), 13,753 output+thinking tok, $1.49, 972.9s.

### 5. Paired McNemar Test (`LLM → Num` vs `Num only` on `test`, n=1821)

| Seed | b (Num✓, LLM→Num✗) | c (Num✗, LLM→Num✓) | Net (c − b) | Exact binomial p | Continuity-corr χ² p |
|---|---|---|---|---|---|
| 100 | 159 | 199 | +40 | 0.03913 | 0.03928 |
| 101 | 147 | 194 | +47 | 0.01262 | 0.01274 |
| 102 | 153 | 195 | +42 | 0.02782 | 0.02796 |
| **Pooled (3 seeds)** | **459** | **588** | **+129** | **7.481e-05** | **7.627e-05** |

*Note:* Pooled discordant counts sum across 3 seeds on the same 1821 test sentences. At the unique-sentence level (mean accuracy across 3 seeds), `LLM → Num` beats `Num only` on **261** sentences vs **201** worse (1359 tied; exact sign-test p = 0.005993).

## Dataset / Run: `results/ext_scale_attn640_gemini-4-neon` (arch=`attn640`, seeds=[0, 1, 2, 3, 4, 5, 6, 7], max replay diff=`0.00e+00`)

### 1. Direction Alignment: cos(Δθ_k, −∇L(θ_{k−1}))

| Trajectory | Round / Scope | cos w/ −∇L_fb (full) | cos w/ −∇L_pool (full) | cos w/ −∇L_dev (full) | cos w/ −∇L_fb (W1/E) | cos w/ −∇L_pool (W1/E) | cos w/ −∇L_dev (W1/E) | accepted |
|---|---|---|---|---|---|---|---|---|
| LLM only | round 1 | 0.010 ± 0.010 | 0.009 ± 0.012 | 0.014 ± 0.015 | 0.013 ± 0.017 | 0.012 ± 0.027 | 0.009 ± 0.022 | 8/8 |
| LLM only | round 2 | 0.034 ± 0.035 | 0.011 ± 0.012 | 0.006 ± 0.008 | 0.063 ± 0.041 | 0.041 ± 0.046 | 0.014 ± 0.012 | 7/8 |
| LLM only | round 3 | 0.018 ± 0.015 | 0.002 ± 0.012 | -0.005 ± 0.006 | 0.038 ± 0.028 | -0.017 ± 0.039 | -0.030 ± 0.034 | 5/8 |
| **LLM only** | **accepted mean** | **0.021 ± 0.024** | **0.008 ± 0.012** | **0.007 ± 0.013** | **0.037 ± 0.036** | **0.015 ± 0.042** | **0.001 ± 0.028** | — |
| Num → LLM | round 1 | 0.155 ± 0.074 | 0.204 ± 0.112 | 0.138 ± 0.077 | 0.053 ± 0.021 | 0.062 ± 0.037 | 0.089 ± 0.039 | 8/8 |
| Num → LLM | round 2 | 0.103 ± 0.045 | 0.102 ± 0.037 | 0.029 ± 0.014 | 0.044 ± 0.028 | 0.015 ± 0.028 | 0.029 ± 0.013 | 8/8 |
| **Num → LLM** | **accepted mean** | **0.129 ± 0.065** | **0.153 ± 0.096** | **0.083 ± 0.078** | **0.049 ± 0.024** | **0.039 ± 0.040** | **0.059 ± 0.042** | — |

Cumulative direction comparisons (from θ0): `cos(T_K(θ0)−θ0, N_G(θ0)−θ0)` = full 0.021 ± 0.054, W1/E 0.028 ± 0.075; `cos(N_G(θ0)−θ0, −∇L_pool(θ0))` = 0.048 ± 0.032; `cos(T_K(θ0)−θ0, −∇L_pool(θ0))` = 0.006 ± 0.008.

### 2. Magnitude, Sparsity & Effective Rank

| Trajectory / Step | ‖Δθ‖₂ | frac changed (>1e-6) | eff rank(ΔW1/ΔE) |
|---|---|---|---|
| LLM only (per accepted round) | 25.87 ± 30.24 | 0.4141 ± 0.4898 | 2.23 ± 0.73 |
| Num → LLM (per accepted round) | 2.74 ± 1.19 | 0.0733 ± 0.0560 | 2.41 ± 1.27 |
| LLM only (cumulative T_K−θ0) | 48.18 ± 39.66 | 0.9987 ± 0.0002 | 2.84 ± 0.80 |
| Num only (cumulative N_G−θ0) | 8.39 ± 0.55 | 1.0000 ± 0.0000 | 1.19 ± 0.11 |
| Num → LLM (cumulative T_K(N_G)−N_G) | 4.33 ± 1.01 | 0.1412 ± 0.0795 | 2.16 ± 1.21 |
| LLM → Num (AdamW delta N_G(T_K)−T_K) | 4.38 ± 0.88 | 0.8585 ± 0.1875 | 3.23 ± 0.61 |

Per-hidden-unit W1/E L2 norms (mean ± SD across seeds; top-2 selected per seed on `T_K(θ0)`):

| State | Top-2 LLM units norm | Remaining units norm |
|---|---|---|
| θ0 | 2.547 ± 0.058 | 2.522 ± 0.024 |
| LLM only T_K(θ0) | 15.008 ± 6.287 | 2.227 ± 1.905 |
| Num only N_G(θ0) | 3.489 ± 0.166 | 3.505 ± 0.115 |
| LLM → Num N_G(T_K(θ0)) | 15.346 ± 6.271 | 3.116 ± 1.705 |
| Num → LLM T_K(N_G(θ0)) | 3.735 ± 0.230 | 3.771 ± 0.298 |

### 3. Lexicon-Unit Survival (`LLM → Num`: `T_K(θ0)` vs `N_G(T_K(θ0))`)

| Group | W1/E cosine similarity | W1/E norm ratio (after/before) | W2 column cosine |
|---|---|---|---|
| Top-2 largest-norm LLM units | 0.9930 ± 0.0032 | 1.028 ± 0.013 | — |
| Remaining units | 0.9237 ± 0.0652 | 1.123 ± 0.116 | — |

### 4. Four-Axis Budget, Iso-Round, Iso-Cost & Early-Stopped Wall-Clock Controls

#### Iso-round slices (matched K)

| K | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | Δ_s (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) | Δ_s (test) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.6876 ± 0.0122 | 0.7130 ± 0.0084 | 0.6882 ± 0.0074 | -0.0248 ± 0.0100 | 0.6673 ± 0.0128 | 0.7057 ± 0.0072 | 0.6840 ± 0.0075 | -0.0217 ± 0.0085 |
| 2 | 0.6899 ± 0.0069 | 0.7129 ± 0.0169 | 0.6921 ± 0.0146 | -0.0208 ± 0.0168 | 0.6752 ± 0.0061 | 0.6977 ± 0.0174 | 0.6831 ± 0.0152 | -0.0146 ± 0.0247 |
| 3 | 0.6919 ± 0.0082 | 0.7189 ± 0.0114 | — | — | 0.6755 ± 0.0082 | 0.7011 ± 0.0140 | — | — |

#### Iso-cost USD slices (step-wise latest round within budget)

| Budget | mean K_init / K_post | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) |
|---|---|---|---|---|---|---|---|
| $0.50 | 0.9 / 0.6 | 0.6633 ± 0.0707 | 0.7097 ± 0.0161 | 0.6845 ± 0.0098 | 0.6453 ± 0.0597 | 0.7001 ± 0.0184 | 0.6798 ± 0.0114 |
| $1.00 | 2.0 / 2.0 | 0.6899 ± 0.0069 | 0.7129 ± 0.0169 | 0.6921 ± 0.0146 | 0.6752 ± 0.0061 | 0.6977 ± 0.0174 | 0.6831 ± 0.0152 |

#### Early-stopped AdamW control within editing wall-clock budget (≤ 50k steps)

| Start | Criterion | Step selected | Wall s | Dev acc | Test acc |
|---|---|---|---|---|---|
| θ0 | best dev CE (early stop) | 1,244 | 0.55 | 0.6945 ± 0.0075 | 0.6864 ± 0.0044 |
| θ0 | best dev acc (early stop) | 1,506 | 0.67 | 0.7007 ± 0.0050 | 0.6860 ± 0.0041 |
| θ0 | unstopped 50k cap | 50,000 | 22.26 | 0.6573 ± 0.0136 | 0.6349 ± 0.0115 |
| N_G(θ0) | best dev CE (early stop) | 425 | 0.19 | 0.6970 ± 0.0069 | 0.6883 ± 0.0040 |
| N_G(θ0) | best dev acc (early stop) | 762 | 0.34 | 0.7013 ± 0.0045 | 0.6864 ± 0.0034 |
| N_G(θ0) | unstopped 50k cap | 50,000 | 22.30 | 0.6593 ± 0.0124 | 0.6348 ± 0.0095 |

Final round budgets (`K_init=3`, `K_post=2`): LLM-only = 768 fwd-equiv (1×), 54,258 output+thinking tok, $1.18, 338.9s; Num→LLM = 512 editing fwd-equiv + 192,000 AdamW fwd-equiv (3×), 42,410 output+thinking tok, $0.88, 251.3s.

### 5. Paired McNemar Test (`LLM → Num` vs `Num only` on `test`, n=1821)

| Seed | b (Num✓, LLM→Num✗) | c (Num✗, LLM→Num✓) | Net (c − b) | Exact binomial p | Continuity-corr χ² p |
|---|---|---|---|---|---|
| 0 | 191 | 270 | +79 | 0.0002717 | 0.0002803 |
| 1 | 187 | 208 | +21 | 0.3143 | 0.3143 |
| 2 | 163 | 192 | +29 | 0.1371 | 0.1373 |
| 3 | 239 | 216 | -23 | 0.3024 | 0.3024 |
| 4 | 177 | 255 | +78 | 0.0002041 | 0.0002117 |
| 5 | 157 | 209 | +52 | 0.007595 | 0.00768 |
| 6 | 158 | 229 | +71 | 0.0003606 | 0.0003733 |
| 7 | 162 | 216 | +54 | 0.006335 | 0.00641 |
| **Pooled (8 seeds)** | **1434** | **1795** | **+361** | **2.272e-10** | **2.369e-10** |

*Note:* Pooled discordant counts sum across 8 seeds on the same 1821 test sentences. At the unique-sentence level (mean accuracy across 8 seeds), `LLM → Num` beats `Num only` on **511** sentences vs **449** worse (861 tied; exact sign-test p = 0.04892).

## Dataset / Run: `results/ext_scale_deepmlp_gemini-4-neon` (arch=`deepmlp`, seeds=[0, 1, 2, 3, 4, 5, 6, 7], max replay diff=`0.00e+00`)

### 1. Direction Alignment: cos(Δθ_k, −∇L(θ_{k−1}))

| Trajectory | Round / Scope | cos w/ −∇L_fb (full) | cos w/ −∇L_pool (full) | cos w/ −∇L_dev (full) | cos w/ −∇L_fb (W1/E) | cos w/ −∇L_pool (W1/E) | cos w/ −∇L_dev (W1/E) | accepted |
|---|---|---|---|---|---|---|---|---|
| LLM only | round 1 | -0.000 ± 0.030 | -0.009 ± 0.043 | -0.010 ± 0.041 | -0.011 ± 0.054 | -0.026 ± 0.118 | -0.024 ± 0.107 | 8/8 |
| LLM only | round 2 | 0.055 ± 0.029 | 0.021 ± 0.029 | 0.013 ± 0.029 | 0.158 ± 0.083 | 0.049 ± 0.085 | 0.017 ± 0.071 | 7/8 |
| LLM only | round 3 | 0.035 ± 0.009 | 0.007 ± 0.011 | -0.001 ± 0.017 | 0.097 ± 0.056 | 0.009 ± 0.038 | -0.011 ± 0.031 | 6/8 |
| **LLM only** | **accepted mean** | **0.028 ± 0.034** | **0.006 ± 0.033** | **0.000 ± 0.032** | **0.076 ± 0.097** | **0.009 ± 0.092** | **-0.007 ± 0.078** | — |
| Num → LLM | round 1 | 0.137 ± 0.053 | -0.000 ± 0.016 | 0.078 ± 0.046 | 0.156 ± 0.051 | -0.003 ± 0.060 | 0.151 ± 0.041 | 8/8 |
| Num → LLM | round 2 | 0.064 ± 0.030 | -0.011 ± 0.022 | 0.017 ± 0.021 | 0.086 ± 0.052 | -0.052 ± 0.043 | 0.065 ± 0.044 | 6/8 |
| **Num → LLM** | **accepted mean** | **0.106 ± 0.057** | **-0.005 ± 0.019** | **0.052 ± 0.048** | **0.126 ± 0.061** | **-0.024 ± 0.057** | **0.114 ± 0.059** | — |

Cumulative direction comparisons (from θ0): `cos(T_K(θ0)−θ0, N_G(θ0)−θ0)` = full -0.024 ± 0.056, W1/E -0.003 ± 0.071; `cos(N_G(θ0)−θ0, −∇L_pool(θ0))` = 0.106 ± 0.112; `cos(T_K(θ0)−θ0, −∇L_pool(θ0))` = -0.009 ± 0.039.

### 2. Magnitude, Sparsity & Effective Rank

| Trajectory / Step | ‖Δθ‖₂ | frac changed (>1e-6) | eff rank(ΔW1/ΔE) |
|---|---|---|---|
| LLM only (per accepted round) | 11.74 ± 14.60 | 0.3971 ± 0.4847 | 2.23 ± 0.82 |
| Num → LLM (per accepted round) | 1.14 ± 0.41 | 0.1053 ± 0.0401 | 3.68 ± 0.92 |
| LLM only (cumulative T_K−θ0) | 24.39 ± 17.20 | 1.0000 ± 0.0000 | 3.04 ± 1.09 |
| Num only (cumulative N_G−θ0) | 5.64 ± 0.15 | 1.0000 ± 0.0001 | 1.94 ± 0.21 |
| Num → LLM (cumulative T_K(N_G)−N_G) | 1.57 ± 0.33 | 0.1784 ± 0.0503 | 3.64 ± 0.80 |
| LLM → Num (AdamW delta N_G(T_K)−T_K) | 1.92 ± 0.23 | 0.3000 ± 0.0815 | 2.85 ± 1.37 |

Per-hidden-unit W1/E L2 norms (mean ± SD across seeds; top-2 selected per seed on `T_K(θ0)`):

| State | Top-2 LLM units norm | Remaining units norm |
|---|---|---|
| θ0 | 0.575 ± 0.009 | 0.578 ± 0.006 |
| LLM only T_K(θ0) | 13.510 ± 11.509 | 1.551 ± 1.465 |
| Num only N_G(θ0) | 1.221 ± 0.113 | 1.243 ± 0.037 |
| LLM → Num N_G(T_K(θ0)) | 13.569 ± 11.432 | 1.566 ± 1.466 |
| Num → LLM T_K(N_G(θ0)) | 1.182 ± 0.133 | 1.207 ± 0.066 |

### 3. Lexicon-Unit Survival (`LLM → Num`: `T_K(θ0)` vs `N_G(T_K(θ0))`)

| Group | W1/E cosine similarity | W1/E norm ratio (after/before) | W2 column cosine |
|---|---|---|---|
| Top-2 largest-norm LLM units | 0.9937 ± 0.0053 | 1.011 ± 0.010 | 0.9969 ± 0.0017 |
| Remaining units | 0.9777 ± 0.0227 | 1.023 ± 0.019 | 0.9946 ± 0.0036 |

### 4. Four-Axis Budget, Iso-Round, Iso-Cost & Early-Stopped Wall-Clock Controls

#### Iso-round slices (matched K)

| K | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | Δ_s (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) | Δ_s (test) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.6650 ± 0.0092 | 0.6928 ± 0.0087 | 0.6717 ± 0.0091 | -0.0211 ± 0.0171 | 0.6567 ± 0.0090 | 0.6762 ± 0.0032 | 0.6517 ± 0.0065 | -0.0245 ± 0.0076 |
| 2 | 0.6650 ± 0.0079 | 0.6897 ± 0.0143 | 0.6717 ± 0.0089 | -0.0179 ± 0.0208 | 0.6579 ± 0.0079 | 0.6728 ± 0.0072 | 0.6518 ± 0.0077 | -0.0209 ± 0.0089 |
| 3 | 0.6669 ± 0.0085 | 0.6881 ± 0.0130 | — | — | 0.6576 ± 0.0069 | 0.6713 ± 0.0070 | — | — |

#### Iso-cost USD slices (step-wise latest round within budget)

| Budget | mean K_init / K_post | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) |
|---|---|---|---|---|---|---|---|
| $0.50 | 1.0 / 1.0 | 0.6650 ± 0.0092 | 0.6928 ± 0.0087 | 0.6717 ± 0.0091 | 0.6567 ± 0.0090 | 0.6762 ± 0.0032 | 0.6517 ± 0.0065 |
| $1.00 | 3.0 / 2.0 | 0.6669 ± 0.0085 | 0.6881 ± 0.0130 | 0.6717 ± 0.0089 | 0.6576 ± 0.0069 | 0.6713 ± 0.0070 | 0.6518 ± 0.0077 |

#### Early-stopped AdamW control within editing wall-clock budget (≤ 50k steps)

| Start | Criterion | Step selected | Wall s | Dev acc | Test acc |
|---|---|---|---|---|---|
| θ0 | best dev CE (early stop) | 688 | 0.07 | 0.6660 ± 0.0056 | 0.6520 ± 0.0061 |
| θ0 | best dev acc (early stop) | 1,944 | 0.19 | 0.6843 ± 0.0051 | 0.6472 ± 0.0061 |
| θ0 | unstopped 50k cap | 50,000 | 4.99 | 0.6455 ± 0.0107 | 0.6220 ± 0.0096 |
| N_G(θ0) | best dev CE (early stop) | 0 | 0.00 | 0.6703 ± 0.0081 | 0.6498 ± 0.0054 |
| N_G(θ0) | best dev acc (early stop) | 1,638 | 0.16 | 0.6838 ± 0.0072 | 0.6446 ± 0.0085 |
| N_G(θ0) | unstopped 50k cap | 50,000 | 4.91 | 0.6442 ± 0.0086 | 0.6229 ± 0.0125 |

Final round budgets (`K_init=3`, `K_post=2`): LLM-only = 768 fwd-equiv (1×), 44,390 output+thinking tok, $0.93, 277.0s; Num→LLM = 512 editing fwd-equiv + 192,000 AdamW fwd-equiv (3×), 35,626 output+thinking tok, $0.72, 222.6s.

### 5. Paired McNemar Test (`LLM → Num` vs `Num only` on `test`, n=1821)

| Seed | b (Num✓, LLM→Num✗) | c (Num✗, LLM→Num✓) | Net (c − b) | Exact binomial p | Continuity-corr χ² p |
|---|---|---|---|---|---|
| 0 | 157 | 214 | +57 | 0.003588 | 0.003645 |
| 1 | 133 | 167 | +34 | 0.05657 | 0.05675 |
| 2 | 121 | 153 | +32 | 0.0609 | 0.0611 |
| 3 | 132 | 187 | +55 | 0.002446 | 0.002499 |
| 4 | 76 | 104 | +28 | 0.04387 | 0.04417 |
| 5 | 107 | 152 | +45 | 0.006148 | 0.006256 |
| 6 | 82 | 134 | +52 | 0.0004918 | 0.0005202 |
| 7 | 206 | 216 | +10 | 0.6614 | 0.6613 |
| **Pooled (8 seeds)** | **1014** | **1327** | **+313** | **1.062e-10** | **1.13e-10** |

*Note:* Pooled discordant counts sum across 8 seeds on the same 1821 test sentences. At the unique-sentence level (mean accuracy across 8 seeds), `LLM → Num` beats `Num only` on **288** sentences vs **221** worse (1312 tied; exact sign-test p = 0.0034).

## Dataset / Run: `results/ext_scale_logreg_gemini-4-neon` (arch=`logreg`, seeds=[0, 1, 2, 3, 4], max replay diff=`0.00e+00`)

### 1. Direction Alignment: cos(Δθ_k, −∇L(θ_{k−1}))

| Trajectory | Round / Scope | cos w/ −∇L_fb (full) | cos w/ −∇L_pool (full) | cos w/ −∇L_dev (full) | cos w/ −∇L_fb (W1/E) | cos w/ −∇L_pool (W1/E) | cos w/ −∇L_dev (W1/E) | accepted |
|---|---|---|---|---|---|---|---|---|
| LLM only | round 1 | 0.245 ± 0.016 | 0.403 ± 0.105 | 0.448 ± 0.060 | 0.276 ± 0.018 | 0.564 ± 0.018 | 0.515 ± 0.024 | 5/5 |
| LLM only | round 2 | 0.218 ± 0.063 | 0.111 ± 0.025 | 0.060 ± 0.066 | 0.246 ± 0.074 | 0.130 ± 0.042 | 0.066 ± 0.068 | 5/5 |
| LLM only | round 3 | 0.146 ± 0.026 | -0.061 ± 0.029 | -0.086 ± 0.037 | 0.156 ± 0.028 | -0.073 ± 0.032 | -0.094 ± 0.039 | 5/5 |
| **LLM only** | **accepted mean** | **0.203 ± 0.057** | **0.151 ± 0.207** | **0.141 ± 0.239** | **0.226 ± 0.068** | **0.207 ± 0.276** | **0.162 ± 0.270** | — |
| Num → LLM | round 1 | 0.248 ± 0.014 | 0.805 ± 0.076 | 0.304 ± 0.017 | 0.248 ± 0.014 | 0.810 ± 0.075 | 0.397 ± 0.020 | 5/5 |
| Num → LLM | round 2 | 0.184 ± 0.051 | 0.280 ± 0.192 | 0.113 ± 0.013 | 0.188 ± 0.052 | 0.313 ± 0.210 | 0.172 ± 0.014 | 5/5 |
| **Num → LLM** | **accepted mean** | **0.216 ± 0.049** | **0.542 ± 0.309** | **0.209 ± 0.102** | **0.218 ± 0.048** | **0.561 ± 0.301** | **0.284 ± 0.120** | — |

Cumulative direction comparisons (from θ0): `cos(T_K(θ0)−θ0, N_G(θ0)−θ0)` = full 0.659 ± 0.011, W1/E 0.659 ± 0.011; `cos(N_G(θ0)−θ0, −∇L_pool(θ0))` = 0.632 ± 0.170; `cos(T_K(θ0)−θ0, −∇L_pool(θ0))` = 0.371 ± 0.098.

### 2. Magnitude, Sparsity & Effective Rank

| Trajectory / Step | ‖Δθ‖₂ | frac changed (>1e-6) | eff rank(ΔW1/ΔE) |
|---|---|---|---|
| LLM only (per accepted round) | 6.64 ± 3.98 | 0.6423 ± 0.2851 | 1.01 ± 0.01 |
| Num → LLM (per accepted round) | 4.00 ± 1.29 | 0.8521 ± 0.3018 | 1.07 ± 0.03 |
| LLM only (cumulative T_K−θ0) | 18.39 ± 1.60 | 1.0000 ± 0.0000 | 1.01 ± 0.00 |
| Num only (cumulative N_G−θ0) | 5.25 ± 0.02 | 1.0000 ± 0.0000 | 1.00 ± 0.00 |
| Num → LLM (cumulative T_K(N_G)−N_G) | 7.20 ± 1.11 | 0.9961 ± 0.0000 | 1.04 ± 0.01 |
| LLM → Num (AdamW delta N_G(T_K)−T_K) | 4.29 ± 0.05 | 1.0000 ± 0.0000 | 1.00 ± 0.00 |

Per-hidden-unit W1/E L2 norms (mean ± SD across seeds; top-2 selected per seed on `T_K(θ0)`):

| State | Top-2 LLM units norm | Remaining units norm |
|---|---|---|
| θ0 | 0.577 ± 0.004 | — |
| LLM only T_K(θ0) | 12.979 ± 1.114 | — |
| Num only N_G(θ0) | 3.735 ± 0.021 | — |
| LLM → Num N_G(T_K(θ0)) | 13.079 ± 0.886 | — |
| Num → LLM T_K(N_G(θ0)) | 8.382 ± 0.920 | — |

### 3. Lexicon-Unit Survival (`LLM → Num`: `T_K(θ0)` vs `N_G(T_K(θ0))`)

| Group | W1/E cosine similarity | W1/E norm ratio (after/before) | W2 column cosine |
|---|---|---|---|
| Top-2 largest-norm LLM units | 0.9727 ± 0.0035 | 1.009 ± 0.019 | — |
| Remaining units | — | — | — |

### 4. Four-Axis Budget, Iso-Round, Iso-Cost & Early-Stopped Wall-Clock Controls

#### Iso-round slices (matched K)

| K | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | Δ_s (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) | Δ_s (test) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.6800 ± 0.0126 | 0.6968 ± 0.0049 | 0.6782 ± 0.0041 | -0.0186 ± 0.0072 | 0.6644 ± 0.0063 | 0.6735 ± 0.0059 | 0.6566 ± 0.0029 | -0.0169 ± 0.0050 |
| 2 | 0.6794 ± 0.0060 | 0.6924 ± 0.0067 | 0.6718 ± 0.0034 | -0.0206 ± 0.0062 | 0.6629 ± 0.0045 | 0.6704 ± 0.0071 | 0.6555 ± 0.0017 | -0.0149 ± 0.0081 |
| 3 | 0.6784 ± 0.0045 | 0.6901 ± 0.0080 | — | — | 0.6615 ± 0.0050 | 0.6690 ± 0.0071 | — | — |

#### Iso-cost USD slices (step-wise latest round within budget)

| Budget | mean K_init / K_post | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) |
|---|---|---|---|---|---|---|---|
| $0.50 | 2.0 / 2.0 | 0.6794 ± 0.0060 | 0.6924 ± 0.0067 | 0.6718 ± 0.0034 | 0.6629 ± 0.0045 | 0.6704 ± 0.0071 | 0.6555 ± 0.0017 |
| $1.00 | 3.0 / 2.0 | 0.6784 ± 0.0045 | 0.6901 ± 0.0080 | 0.6718 ± 0.0034 | 0.6615 ± 0.0050 | 0.6690 ± 0.0071 | 0.6555 ± 0.0017 |

#### Early-stopped AdamW control within editing wall-clock budget (≤ 50k steps)

| Start | Criterion | Step selected | Wall s | Dev acc | Test acc |
|---|---|---|---|---|---|
| θ0 | best dev CE (early stop) | 2,660 | 0.13 | 0.6644 ± 0.0021 | 0.6500 ± 0.0020 |
| θ0 | best dev acc (early stop) | 7,150 | 0.34 | 0.6798 ± 0.0021 | 0.6507 ± 0.0090 |
| θ0 | unstopped 50k cap | 50,000 | 2.43 | 0.6654 ± 0.0063 | 0.6326 ± 0.0055 |
| N_G(θ0) | best dev CE (early stop) | 1,470 | 0.07 | 0.6658 ± 0.0028 | 0.6518 ± 0.0016 |
| N_G(θ0) | best dev acc (early stop) | 6,360 | 0.30 | 0.6787 ± 0.0010 | 0.6499 ± 0.0069 |
| N_G(θ0) | unstopped 50k cap | 50,000 | 2.40 | 0.6654 ± 0.0063 | 0.6326 ± 0.0055 |

Final round budgets (`K_init=3`, `K_post=2`): LLM-only = 768 fwd-equiv (1×), 31,668 output+thinking tok, $0.54, 197.1s; Num→LLM = 512 editing fwd-equiv + 192,000 AdamW fwd-equiv (3×), 25,477 output+thinking tok, $0.42, 154.5s.

### 5. Paired McNemar Test (`LLM → Num` vs `Num only` on `test`, n=1821)

| Seed | b (Num✓, LLM→Num✗) | c (Num✗, LLM→Num✓) | Net (c − b) | Exact binomial p | Continuity-corr χ² p |
|---|---|---|---|---|---|
| 0 | 119 | 132 | +13 | 0.4489 | 0.4488 |
| 1 | 178 | 226 | +48 | 0.01926 | 0.01937 |
| 2 | 110 | 133 | +23 | 0.158 | 0.1582 |
| 3 | 107 | 113 | +6 | 0.7361 | 0.736 |
| 4 | 189 | 219 | +30 | 0.151 | 0.1511 |
| **Pooled (5 seeds)** | **703** | **823** | **+120** | **0.002306** | **0.002317** |

*Note:* Pooled discordant counts sum across 5 seeds on the same 1821 test sentences. At the unique-sentence level (mean accuracy across 5 seeds), `LLM → Num` beats `Num only` on **290** sentences vs **246** worse (1285 tied; exact sign-test p = 0.06317).

## Dataset / Run: `results/pilot_gemini-4-neon` (arch=`mlp`, seeds=[100, 101, 102], max replay diff=`0.00e+00`)

### 1. Direction Alignment: cos(Δθ_k, −∇L(θ_{k−1}))

| Trajectory | Round / Scope | cos w/ −∇L_fb (full) | cos w/ −∇L_pool (full) | cos w/ −∇L_dev (full) | cos w/ −∇L_fb (W1/E) | cos w/ −∇L_pool (W1/E) | cos w/ −∇L_dev (W1/E) | accepted |
|---|---|---|---|---|---|---|---|---|
| LLM only | round 1 | 0.000 ± 0.005 | 0.005 ± 0.005 | 0.003 ± 0.007 | -0.027 ± 0.014 | -0.050 ± 0.040 | -0.040 ± 0.030 | 3/3 |
| LLM only | round 2 | 0.032 ± 0.012 | 0.009 ± 0.015 | 0.007 ± 0.008 | 0.056 ± 0.019 | 0.017 ± 0.025 | 0.014 ± 0.015 | 3/3 |
| LLM only | round 3 | 0.103 ± 0.063 | 0.054 ± 0.053 | 0.055 ± 0.061 | 0.127 ± 0.093 | -0.038 ± 0.001 | -0.052 ± 0.007 | 2/3 |
| **LLM only** | **accepted mean** | **0.038 ± 0.050** | **0.018 ± 0.031** | **0.018 ± 0.033** | **0.042 ± 0.075** | **-0.022 ± 0.041** | **-0.023 ± 0.036** | — |
| Num → LLM | round 1 | 0.173 ± 0.014 | 0.210 ± 0.109 | 0.139 ± 0.007 | 0.125 ± 0.053 | 0.075 ± 0.134 | 0.202 ± 0.015 | 3/3 |
| Num → LLM | round 2 | 0.150 ± 0.056 | 0.096 ± 0.085 | -0.009 ± 0.024 | 0.160 ± 0.071 | 0.039 ± 0.092 | 0.074 ± 0.036 | 2/3 |
| **Num → LLM** | **accepted mean** | **0.164 ± 0.032** | **0.164 ± 0.108** | **0.080 ± 0.082** | **0.139 ± 0.055** | **0.061 ± 0.107** | **0.151 ± 0.073** | — |

Cumulative direction comparisons (from θ0): `cos(T_K(θ0)−θ0, N_G(θ0)−θ0)` = full -0.026 ± 0.014, W1/E -0.016 ± 0.010; `cos(N_G(θ0)−θ0, −∇L_pool(θ0))` = 0.062 ± 0.018; `cos(T_K(θ0)−θ0, −∇L_pool(θ0))` = 0.004 ± 0.010.

### 2. Magnitude, Sparsity & Effective Rank

| Trajectory / Step | ‖Δθ‖₂ | frac changed (>1e-6) | eff rank(ΔW1/ΔE) |
|---|---|---|---|
| LLM only (per accepted round) | 10.93 ± 5.74 | 0.4031 ± 0.4951 | 2.88 ± 1.42 |
| Num → LLM (per accepted round) | 1.49 ± 0.75 | 0.1438 ± 0.0619 | 2.54 ± 0.44 |
| LLM only (cumulative T_K−θ0) | 18.30 ± 5.98 | 0.9999 ± 0.0001 | 3.70 ± 1.95 |
| Num only (cumulative N_G−θ0) | 5.38 ± 0.01 | 1.0000 ± 0.0000 | 1.54 ± 0.12 |
| Num → LLM (cumulative T_K(N_G)−N_G) | 2.18 ± 0.35 | 0.2216 ± 0.0680 | 2.67 ± 0.58 |
| LLM → Num (AdamW delta N_G(T_K)−T_K) | 1.83 ± 0.36 | 0.2968 ± 0.1541 | 2.89 ± 0.28 |

Per-hidden-unit W1/E L2 norms (mean ± SD across seeds; top-2 selected per seed on `T_K(θ0)`):

| State | Top-2 LLM units norm | Remaining units norm |
|---|---|---|
| θ0 | 0.568 ± 0.009 | 0.577 ± 0.002 |
| LLM only T_K(θ0) | 9.290 ± 4.492 | 1.645 ± 0.676 |
| Num only N_G(θ0) | 1.378 ± 0.036 | 1.355 ± 0.021 |
| LLM → Num N_G(T_K(θ0)) | 9.297 ± 4.441 | 1.661 ± 0.690 |
| Num → LLM T_K(N_G(θ0)) | 1.454 ± 0.090 | 1.432 ± 0.067 |

### 3. Lexicon-Unit Survival (`LLM → Num`: `T_K(θ0)` vs `N_G(T_K(θ0))`)

| Group | W1/E cosine similarity | W1/E norm ratio (after/before) | W2 column cosine |
|---|---|---|---|
| Top-2 largest-norm LLM units | 0.9948 ± 0.0039 | 1.003 ± 0.006 | 0.9993 ± 0.0011 |
| Remaining units | 0.9909 ± 0.0079 | 1.006 ± 0.016 | 0.9996 ± 0.0008 |

### 4. Four-Axis Budget, Iso-Round, Iso-Cost & Early-Stopped Wall-Clock Controls

#### Iso-round slices (matched K)

| K | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | Δ_s (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) | Δ_s (test) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.6682 ± 0.0157 | 0.6942 ± 0.0033 | 0.6743 ± 0.0050 | -0.0199 ± 0.0048 | 0.6564 ± 0.0130 | 0.6736 ± 0.0066 | 0.6522 ± 0.0014 | -0.0214 ± 0.0052 |
| 2 | 0.6697 ± 0.0080 | 0.6896 ± 0.0107 | 0.6720 ± 0.0046 | -0.0176 ± 0.0063 | 0.6520 ± 0.0113 | 0.6681 ± 0.0078 | 0.6515 ± 0.0008 | -0.0167 ± 0.0081 |
| 3 | 0.6728 ± 0.0053 | 0.6934 ± 0.0161 | — | — | 0.6528 ± 0.0070 | 0.6701 ± 0.0071 | — | — |

#### Iso-cost USD slices (step-wise latest round within budget)

| Budget | mean K_init / K_post | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) |
|---|---|---|---|---|---|---|---|
| $0.50 | 1.0 / 1.0 | 0.6682 ± 0.0157 | 0.6942 ± 0.0033 | 0.6743 ± 0.0050 | 0.6564 ± 0.0130 | 0.6736 ± 0.0066 | 0.6522 ± 0.0014 |
| $1.00 | 3.0 / 2.0 | 0.6728 ± 0.0053 | 0.6934 ± 0.0161 | 0.6720 ± 0.0046 | 0.6528 ± 0.0070 | 0.6701 ± 0.0071 | 0.6515 ± 0.0008 |

#### Early-stopped AdamW control within editing wall-clock budget (≤ 50k steps)

| Start | Criterion | Step selected | Wall s | Dev acc | Test acc |
|---|---|---|---|---|---|
| θ0 | best dev CE (early stop) | 1,117 | 0.08 | 0.6693 ± 0.0007 | 0.6493 ± 0.0008 |
| θ0 | best dev acc (early stop) | 3,633 | 0.27 | 0.6835 ± 0.0087 | 0.6469 ± 0.0077 |
| θ0 | unstopped 50k cap | 50,000 | 3.69 | 0.6541 ± 0.0167 | 0.6335 ± 0.0039 |
| N_G(θ0) | best dev CE (early stop) | 100 | 0.01 | 0.6701 ± 0.0007 | 0.6507 ± 0.0011 |
| N_G(θ0) | best dev acc (early stop) | 4,183 | 0.31 | 0.6835 ± 0.0094 | 0.6412 ± 0.0041 |
| N_G(θ0) | unstopped 50k cap | 50,000 | 3.72 | 0.6533 ± 0.0173 | 0.6304 ± 0.0056 |

Final round budgets (`K_init=3`, `K_post=2`): LLM-only = 768 fwd-equiv (1×), 44,008 output+thinking tok, $0.92, 274.4s; Num→LLM = 512 editing fwd-equiv + 192,000 AdamW fwd-equiv (3×), 32,717 output+thinking tok, $0.66, 202.5s.

### 5. Paired McNemar Test (`LLM → Num` vs `Num only` on `test`, n=1821)

| Seed | b (Num✓, LLM→Num✗) | c (Num✗, LLM→Num✓) | Net (c − b) | Exact binomial p | Continuity-corr χ² p |
|---|---|---|---|---|---|
| 100 | 136 | 158 | +22 | 0.2206 | 0.2207 |
| 101 | 203 | 253 | +50 | 0.02165 | 0.02175 |
| 102 | 155 | 194 | +39 | 0.04179 | 0.04194 |
| **Pooled (3 seeds)** | **494** | **605** | **+111** | **0.000898** | **0.0009062** |

*Note:* Pooled discordant counts sum across 3 seeds on the same 1821 test sentences. At the unique-sentence level (mean accuracy across 3 seeds), `LLM → Num` beats `Num only` on **302** sentences vs **254** worse (1265 tied; exact sign-test p = 0.04614).

## Dataset / Run: `results/ext_tools_numpy_gemini-4-neon` (arch=`mlp`, seeds=[100, 101, 102], max replay diff=`0.00e+00`)

### 1. Direction Alignment: cos(Δθ_k, −∇L(θ_{k−1}))

| Trajectory | Round / Scope | cos w/ −∇L_fb (full) | cos w/ −∇L_pool (full) | cos w/ −∇L_dev (full) | cos w/ −∇L_fb (W1/E) | cos w/ −∇L_pool (W1/E) | cos w/ −∇L_dev (W1/E) | accepted |
|---|---|---|---|---|---|---|---|---|
| LLM only | round 1 | 0.009 ± 0.018 | 0.009 ± 0.018 | 0.014 ± 0.023 | -0.018 ± 0.043 | -0.041 ± 0.082 | -0.012 ± 0.088 | 3/3 |
| LLM only | round 2 | 0.009 ± 0.003 | 0.002 ± 0.001 | 0.002 ± 0.001 | 0.009 ± 0.001 | -0.000 ± 0.003 | 0.000 ± 0.001 | 2/3 |
| LLM only | round 3 | 0.018 ± 0.014 | 0.005 ± 0.007 | 0.005 ± 0.007 | 0.020 ± 0.017 | 0.001 ± 0.002 | -0.004 ± 0.006 | 3/3 |
| **LLM only** | **accepted mean** | **0.012 ± 0.013** | **0.006 ± 0.011** | **0.008 ± 0.014** | **0.003 ± 0.031** | **-0.015 ± 0.049** | **-0.006 ± 0.048** | — |
| Num → LLM | round 1 | 0.123 ± 0.091 | 0.144 ± 0.204 | 0.133 ± 0.014 | 0.083 ± 0.030 | -0.026 ± 0.036 | 0.200 ± 0.035 | 2/3 |
| Num → LLM | round 2 | 0.141 ± 0.100 | 0.100 ± 0.225 | 0.104 ± 0.054 | 0.098 ± 0.076 | -0.156 ± 0.169 | 0.143 ± 0.105 | 3/3 |
| **Num → LLM** | **accepted mean** | **0.134 ± 0.084** | **0.118 ± 0.191** | **0.116 ± 0.042** | **0.092 ± 0.056** | **-0.104 ± 0.141** | **0.166 ± 0.083** | — |

Cumulative direction comparisons (from θ0): `cos(T_K(θ0)−θ0, N_G(θ0)−θ0)` = full 0.059 ± 0.048, W1/E 0.056 ± 0.040; `cos(N_G(θ0)−θ0, −∇L_pool(θ0))` = 0.062 ± 0.018; `cos(T_K(θ0)−θ0, −∇L_pool(θ0))` = 0.009 ± 0.013.

### 2. Magnitude, Sparsity & Effective Rank

| Trajectory / Step | ‖Δθ‖₂ | frac changed (>1e-6) | eff rank(ΔW1/ΔE) |
|---|---|---|---|
| LLM only (per accepted round) | 27.80 ± 21.50 | 0.4014 ± 0.4963 | 2.15 ± 0.40 |
| Num → LLM (per accepted round) | 1.21 ± 0.42 | 0.1992 ± 0.0968 | 2.14 ± 0.75 |
| LLM only (cumulative T_K−θ0) | 65.21 ± 62.93 | 0.9999 ± 0.0001 | 2.27 ± 0.48 |
| Num only (cumulative N_G−θ0) | 5.38 ± 0.01 | 1.0000 ± 0.0000 | 1.54 ± 0.12 |
| Num → LLM (cumulative T_K(N_G)−N_G) | 1.72 ± 0.50 | 0.2883 ± 0.1380 | 1.83 ± 0.11 |
| LLM → Num (AdamW delta N_G(T_K)−T_K) | 2.33 ± 0.18 | 0.5473 ± 0.1207 | 5.28 ± 1.95 |

Per-hidden-unit W1/E L2 norms (mean ± SD across seeds; top-2 selected per seed on `T_K(θ0)`):

| State | Top-2 LLM units norm | Remaining units norm |
|---|---|---|
| θ0 | 0.571 ± 0.016 | 0.576 ± 0.002 |
| LLM only T_K(θ0) | 36.716 ± 39.712 | 5.632 ± 3.955 |
| Num only N_G(θ0) | 1.381 ± 0.211 | 1.355 ± 0.047 |
| LLM → Num N_G(T_K(θ0)) | 36.615 ± 39.586 | 5.640 ± 3.910 |
| Num → LLM T_K(N_G(θ0)) | 1.390 ± 0.185 | 1.374 ± 0.063 |

### 3. Lexicon-Unit Survival (`LLM → Num`: `T_K(θ0)` vs `N_G(T_K(θ0))`)

| Group | W1/E cosine similarity | W1/E norm ratio (after/before) | W2 column cosine |
|---|---|---|---|
| Top-2 largest-norm LLM units | 0.9989 ± 0.0009 | 0.998 ± 0.005 | 0.9996 ± 0.0006 |
| Remaining units | 0.9853 ± 0.0140 | 1.011 ± 0.017 | 1.0000 ± 0.0001 |

### 4. Four-Axis Budget, Iso-Round, Iso-Cost & Early-Stopped Wall-Clock Controls

#### Iso-round slices (matched K)

| K | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | Δ_s (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) | Δ_s (test) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.6728 ± 0.0123 | 0.6854 ± 0.0024 | 0.6720 ± 0.0020 | -0.0134 ± 0.0040 | 0.6608 ± 0.0058 | 0.6789 ± 0.0047 | 0.6528 ± 0.0050 | -0.0262 ± 0.0084 |
| 2 | 0.6728 ± 0.0123 | 0.6793 ± 0.0081 | 0.6743 ± 0.0053 | -0.0050 ± 0.0070 | 0.6636 ± 0.0091 | 0.6729 ± 0.0040 | 0.6524 ± 0.0016 | -0.0205 ± 0.0042 |
| 3 | 0.6686 ± 0.0109 | 0.6751 ± 0.0120 | — | — | 0.6619 ± 0.0069 | 0.6698 ± 0.0044 | — | — |

#### Iso-cost USD slices (step-wise latest round within budget)

| Budget | mean K_init / K_post | LLM only (dev) | LLM → Num (dev) | Num → LLM (dev) | LLM only (test) | LLM → Num (test) | Num → LLM (test) |
|---|---|---|---|---|---|---|---|
| $0.50 | 0.0 / 0.0 | 0.4908 ± 0.0000 | 0.6716 ± 0.0024 | 0.6716 ± 0.0024 | 0.5008 ± 0.0000 | 0.6498 ± 0.0008 | 0.6498 ± 0.0008 |
| $1.00 | 1.0 / 1.0 | 0.6728 ± 0.0123 | 0.6854 ± 0.0024 | 0.6720 ± 0.0020 | 0.6608 ± 0.0058 | 0.6789 ± 0.0047 | 0.6528 ± 0.0050 |

#### Early-stopped AdamW control within editing wall-clock budget (≤ 50k steps)

| Start | Criterion | Step selected | Wall s | Dev acc | Test acc |
|---|---|---|---|---|---|
| θ0 | best dev CE (early stop) | 1,117 | 0.08 | 0.6693 ± 0.0007 | 0.6493 ± 0.0008 |
| θ0 | best dev acc (early stop) | 3,633 | 0.27 | 0.6835 ± 0.0087 | 0.6469 ± 0.0077 |
| θ0 | unstopped 50k cap | 50,000 | 3.67 | 0.6541 ± 0.0167 | 0.6335 ± 0.0039 |
| N_G(θ0) | best dev CE (early stop) | 100 | 0.01 | 0.6701 ± 0.0007 | 0.6507 ± 0.0011 |
| N_G(θ0) | best dev acc (early stop) | 4,183 | 0.31 | 0.6835 ± 0.0094 | 0.6412 ± 0.0041 |
| N_G(θ0) | unstopped 50k cap | 50,000 | 3.76 | 0.6533 ± 0.0173 | 0.6304 ± 0.0056 |

Final round budgets (`K_init=3`, `K_post=2`): LLM-only = 997 fwd-equiv (1×), 76,692 output+thinking tok, $1.82, 537.3s; Num→LLM = 667 editing fwd-equiv + 192,000 AdamW fwd-equiv (3×), 44,030 output+thinking tok, $1.14, 347.0s.

### 5. Paired McNemar Test (`LLM → Num` vs `Num only` on `test`, n=1821)

| Seed | b (Num✓, LLM→Num✗) | c (Num✗, LLM→Num✓) | Net (c − b) | Exact binomial p | Continuity-corr χ² p |
|---|---|---|---|---|---|
| 100 | 202 | 244 | +42 | 0.05209 | 0.05221 |
| 101 | 135 | 173 | +38 | 0.03484 | 0.03501 |
| 102 | 132 | 161 | +29 | 0.1017 | 0.1019 |
| **Pooled (3 seeds)** | **469** | **578** | **+109** | **0.0008365** | **0.0008447** |

*Note:* Pooled discordant counts sum across 3 seeds on the same 1821 test sentences. At the unique-sentence level (mean accuracy across 3 seeds), `LLM → Num` beats `Num only` on **329** sentences vs **278** worse (1214 tied; exact sign-test p = 0.04233).

## Cross-Run Comparison (Matched K = min(K_init, K_post), plus K=2 slice)

| Run | Arch | Seeds | Matched K | Num only (dev) | LLM only@K (dev) | LLM→Num@K (dev) | Num→LLM@K (dev) | Δ_s@K (dev) | Δ_s@K=2 (dev) | Cost/seed |
|---|---|---|---|---|---|---|---|---|---|---|
| `main` | `mlp` | 5 | 10 | 0.6679 ± 0.0043 | 0.6326 ± 0.0199 | 0.6766 ± 0.0033 | 0.6679 ± 0.0065 | -0.0087 ± 0.0075 | -0.0174 ± 0.0129 | $4.59 |
| `pilot` | `mlp` | 3 | 5 | 0.6716 ± 0.0024 | 0.6334 ± 0.0095 | 0.6732 ± 0.0143 | 0.6728 ± 0.0057 | -0.0004 ± 0.0199 | -0.0107 ± 0.0024 | $2.34 |
| `ext_tools_calc` | `mlp` | 3 | 5 | 0.6716 ± 0.0024 | 0.6495 ± 0.0178 | 0.6804 ± 0.0048 | 0.6747 ± 0.0007 | -0.0057 ± 0.0041 | -0.0172 ± 0.0030 | $2.97 |
| `ext_tools_calcdot` | `mlp` | 3 | 5 | 0.6716 ± 0.0024 | 0.6407 ± 0.0118 | 0.6827 ± 0.0096 | 0.6797 ± 0.0088 | -0.0031 ± 0.0037 | -0.0176 ± 0.0142 | $2.58 |
| `ext_tools_numpy` | `mlp` | 3 | 5 | 0.6716 ± 0.0024 | 0.6479 ± 0.0289 | 0.6923 ± 0.0098 | 0.6724 ± 0.0035 | -0.0199 ± 0.0129 | -0.0233 ± 0.0104 | $2.91 |
| `ext_scale_attn640_gemini-4-neon` | `attn640` | 8 | 2 | 0.6802 ± 0.0077 | 0.6899 ± 0.0069 | 0.7129 ± 0.0169 | 0.6921 ± 0.0146 | -0.0208 ± 0.0168 | -0.0208 ± 0.0168 | $2.06 |
| `ext_scale_deepmlp_gemini-4-neon` | `deepmlp` | 8 | 2 | 0.6703 ± 0.0081 | 0.6650 ± 0.0079 | 0.6897 ± 0.0143 | 0.6717 ± 0.0089 | -0.0179 ± 0.0208 | -0.0179 ± 0.0208 | $1.65 |
| `ext_scale_logreg_gemini-4-neon` | `logreg` | 5 | 2 | 0.6743 ± 0.0039 | 0.6794 ± 0.0060 | 0.6924 ± 0.0067 | 0.6718 ± 0.0034 | -0.0206 ± 0.0062 | -0.0206 ± 0.0062 | $0.96 |
| `pilot_gemini-4-neon` | `mlp` | 3 | 2 | 0.6716 ± 0.0024 | 0.6697 ± 0.0080 | 0.6896 ± 0.0107 | 0.6720 ± 0.0046 | -0.0176 ± 0.0063 | -0.0176 ± 0.0063 | $1.58 |
| `ext_tools_numpy_gemini-4-neon` | `mlp` | 3 | 2 | 0.6716 ± 0.0024 | 0.6728 ± 0.0123 | 0.6793 ± 0.0081 | 0.6743 ± 0.0053 | -0.0050 ± 0.0070 | -0.0050 ± 0.0070 | $2.96 |
