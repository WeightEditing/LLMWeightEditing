
### Accuracy / macro-F1 / cross-entropy on **dev** (mean ± SD over 5 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.6722 ± 0.0099 | 0.6708 ± 0.0118 | 0.6128 ± 0.0045 | 0.667 0.678 0.678 0.681 0.657 |
| LLM only  T_K(θ0) | 0.6667 ± 0.0070 | 0.6650 ± 0.0067 | 0.5965 ± 0.0046 | 0.666 0.678 0.665 0.666 0.658 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.6745 ± 0.0093 | 0.6722 ± 0.0120 | 0.6047 ± 0.0078 | 0.670 0.675 0.680 0.686 0.662 |
| LLM → numerical  N_G(T_K(θ0)) | 0.6892 ± 0.0150 | 0.6889 ± 0.0151 | 0.5819 ± 0.0061 | 0.711 0.687 0.694 0.670 0.685 |
| Numerical → random sparse perturbation | 0.6720 ± 0.0142 | 0.6706 ± 0.0158 | 0.6159 ± 0.0093 | 0.677 0.678 0.678 0.681 0.647 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.6431 ± 0.0108 | 0.6426 ± 0.0106 | 3.2675 ± 0.3500 | 0.642 0.658 0.648 0.638 0.630 |
| Random sparse perturbation only (from θ0) | 0.5092 ± 0.0211 | 0.3615 ± 0.0446 | 0.6953 ± 0.0055 | 0.542 0.491 0.510 0.511 0.491 |
| θ0 (untrained) | 0.5021 ± 0.0103 | 0.3346 ± 0.0051 | 0.6959 ± 0.0055 | 0.510 0.491 0.509 0.509 0.491 |
| LLM only (matched K=2) | 0.6656 ± 0.0060 | 0.6636 ± 0.0054 | 0.5949 ± 0.0038 | 0.669 0.672 0.665 0.656 0.666 |
| LLM → numerical (matched K=2) | 0.6846 ± 0.0131 | 0.6838 ± 0.0135 | 0.5794 ± 0.0050 | 0.698 0.669 0.694 0.673 0.689 |

### Accuracy / macro-F1 / cross-entropy on **feedback** (mean ± SD over 5 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.7672 ± 0.0150 | 0.7658 ± 0.0164 | 0.5042 ± 0.0071 | 0.758 0.766 0.789 0.773 0.750 |
| LLM only  T_K(θ0) | 0.7047 ± 0.0169 | 0.6979 ± 0.0224 | 0.5561 ± 0.0138 | 0.727 0.711 0.688 0.711 0.688 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.7906 ± 0.0128 | 0.7890 ± 0.0150 | 0.4678 ± 0.0069 | 0.781 0.797 0.797 0.805 0.773 |
| LLM → numerical  N_G(T_K(θ0)) | 0.7656 ± 0.0110 | 0.7652 ± 0.0113 | 0.5092 ± 0.0134 | 0.781 0.773 0.758 0.758 0.758 |
| Numerical → random sparse perturbation | 0.7656 ± 0.0166 | 0.7640 ± 0.0185 | 0.4976 ± 0.0092 | 0.750 0.766 0.789 0.773 0.750 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.9172 ± 0.0043 | 0.9172 ± 0.0043 | 0.1694 ± 0.0057 | 0.914 0.922 0.914 0.922 0.914 |
| Random sparse perturbation only (from θ0) | 0.5078 ± 0.0327 | 0.3575 ± 0.0468 | 0.6948 ± 0.0071 | 0.555 0.477 0.516 0.516 0.477 |
| θ0 (untrained) | 0.5047 ± 0.0257 | 0.3353 ± 0.0114 | 0.6965 ± 0.0073 | 0.523 0.477 0.523 0.523 0.477 |
| LLM only (matched K=2) | 0.7016 ± 0.0160 | 0.6946 ± 0.0212 | 0.5653 ± 0.0124 | 0.727 0.703 0.688 0.703 0.688 |
| LLM → numerical (matched K=2) | 0.7562 ± 0.0116 | 0.7546 ± 0.0137 | 0.5194 ± 0.0134 | 0.758 0.742 0.758 0.773 0.750 |

### Paired differences in accuracy on **dev** (seed-level; exploratory)

| Difference | mean | 95% t-CI | sign-flip p | +/− seeds | per seed |
|---|---|---|---|---|---|
| Delta_s = A(num_then_llm) - A(llm_then_num) | -0.0101 | [-0.0339, +0.0137] | 0.312 | 2/3 | -0.029 +0.007 -0.014 +0.013 -0.028 |
| num_then_llm - num_only | +0.0023 | [-0.0012, +0.0058] | 0.250 | 4/1 | +0.002 -0.002 +0.002 +0.005 +0.005 |
| llm_then_num - num_only | +0.0170 | [-0.0085, +0.0425] | 0.188 | 4/1 | +0.044 +0.009 +0.016 -0.011 +0.028 |
| llm_only - num_only | -0.0055 | [-0.0150, +0.0040] | 0.375 | 1/3 | -0.001 +0.000 -0.013 -0.015 +0.001 |
| num_then_llm - num_then_perturb | +0.0025 | [-0.0077, +0.0127] | 0.688 | 3/2 | -0.007 -0.002 +0.002 +0.005 +0.015 |
| num_then_llm - num_continued_wallclock | +0.0314 | [+0.0176, +0.0453] | 0.062 | 5/0 | +0.028 +0.017 +0.032 +0.048 +0.032 |
| llm_then_num_x1 - num_only_x1 | +0.0170 | [-0.0085, +0.0425] | 0.188 | 4/1 | +0.044 +0.009 +0.016 -0.011 +0.028 |
| llm_then_num_x0.1 - num_only_x0.1 | +0.1511 | [+0.1115, +0.1908] | 0.062 | 5/0 | +0.167 +0.095 +0.159 +0.159 +0.174 |
| llm_then_num_x0.01 - num_only_x0.01 | +0.1644 | [+0.1533, +0.1756] | 0.062 | 5/0 | +0.163 +0.178 +0.156 +0.157 +0.169 |

### Corrected vs. newly introduced errors (summed over seeds)

| Transition | split | corrected | introduced | net | per seed (corrected/introduced) |
|---|---|---|---|---|---|
| num_only->num_then_llm | dev | 131 | 121 | +10 | 25/23 18/20 27/25 33/29 28/24 |
| num_only->num_then_perturb | dev | 48 | 49 | -1 | 23/15 0/0 0/0 0/0 25/34 |
| num_only->num_continued_wallclock | dev | 401 | 528 | -127 | 98/120 71/88 67/93 61/99 104/128 |
| theta0->llm_only | dev | 1436 | 718 | +718 | 332/196 259/96 261/125 271/134 313/167 |
| num_only->num_then_llm | feedback | 27 | 12 | +15 | 6/3 5/1 4/3 7/3 5/2 |
| num_only->num_then_perturb | feedback | 3 | 4 | -1 | 2/3 0/0 0/0 0/0 1/1 |
| num_only->num_continued_wallclock | feedback | 117 | 21 | +96 | 28/8 21/1 19/3 20/1 29/8 |
| theta0->llm_only | feedback | 218 | 90 | +128 | 50/24 44/14 32/11 35/11 57/30 |

### Compatibility: AdamW continuation of T_K(θ0) at m × lr (dev)

| m | acc: LLM-start | acc: random-start | retention of LLM-correct examples | random-start acc on those examples | agreement with T_K(θ0) | rel. param change |
|---|---|---|---|---|---|---|
| 1 | 0.6892 ± 0.0150 | 0.6722 ± 0.0099 | 0.911 | 0.810 | 0.859 | 0.120 |
| 0.1 | 0.6683 ± 0.0052 | 0.5172 ± 0.0293 | 0.957 | 0.511 | 0.940 | 0.014 |
| 0.01 | 0.6663 ± 0.0047 | 0.5018 ± 0.0100 | 0.969 | 0.506 | 0.959 | 0.001 |

### Cost accounting (per seed, mean)

| Item | LLM-only trajectory | Num→LLM trajectory |
|---|---|---|
| rounds | 3.00 | 2.00 |
| accepted | 2.80 | 1.80 |
| rejected | 0.20 | 0.20 |
| invalid | 0.00 | 0.00 |
| params_changed_accepted | 4,612.20 | 764.80 |
| editor_input_tokens | 91,802.20 | 61,018.20 |
| editor_output_tokens | 43,717.00 | 34,324.40 |
| editor_thinking_tokens | 38,414.20 | 31,444.40 |
| editor_cost_usd | 0.91 | 0.70 |
| editor_wall_s | 274.45 | 221.28 |
| target_forward_examples | 768.00 | 512.00 |
| backward_steps | 0.00 | 0.00 |

Numerical phase N_G: 1000 backward steps, 64,000 forward examples, 0.096s wall per 1k steps on CPU. Continued-AdamW control ran 50,000 steps (cap binding in 5/5 seeds; wall-clock budget 221s). Perturbation control accepted 0.4/2 candidates on average.
Total editor cost for the phase: $8.06.