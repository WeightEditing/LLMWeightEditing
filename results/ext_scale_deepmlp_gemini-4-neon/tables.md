
### Accuracy / macro-F1 / cross-entropy on **dev** (mean ± SD over 8 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.6703 ± 0.0081 | 0.6687 ± 0.0096 | 0.6134 ± 0.0039 | 0.667 0.678 0.678 0.681 0.657 0.666 0.665 0.670 |
| LLM only  T_K(θ0) | 0.6669 ± 0.0085 | 0.6647 ± 0.0085 | 0.5976 ± 0.0059 | 0.666 0.678 0.665 0.666 0.658 0.681 0.658 0.662 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.6717 ± 0.0089 | 0.6692 ± 0.0111 | 0.6037 ± 0.0078 | 0.670 0.675 0.680 0.686 0.662 0.663 0.663 0.675 |
| LLM → numerical  N_G(T_K(θ0)) | 0.6881 ± 0.0130 | 0.6871 ± 0.0134 | 0.5789 ± 0.0075 | 0.711 0.687 0.694 0.670 0.685 0.695 0.690 0.673 |
| Numerical → random sparse perturbation | 0.6702 ± 0.0111 | 0.6686 ± 0.0124 | 0.6154 ± 0.0073 | 0.677 0.678 0.678 0.681 0.647 0.666 0.665 0.670 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.6442 ± 0.0086 | 0.6439 ± 0.0085 | 3.3897 ± 0.4444 | 0.642 0.658 0.648 0.638 0.630 0.646 0.650 0.642 |
| Random sparse perturbation only (from θ0) | 0.5022 ± 0.0212 | 0.3502 ± 0.0372 | 0.6961 ± 0.0046 | 0.542 0.491 0.510 0.511 0.491 0.491 0.509 0.471 |
| θ0 (untrained) | 0.5001 ± 0.0100 | 0.3336 ± 0.0048 | 0.6959 ± 0.0044 | 0.510 0.491 0.509 0.509 0.491 0.491 0.509 0.491 |
| LLM only (matched K=2) | 0.6650 ± 0.0079 | 0.6624 ± 0.0083 | 0.5962 ± 0.0046 | 0.669 0.672 0.665 0.656 0.666 0.678 0.658 0.656 |
| LLM → numerical (matched K=2) | 0.6897 ± 0.0143 | 0.6889 ± 0.0147 | 0.5768 ± 0.0065 | 0.698 0.669 0.694 0.673 0.689 0.714 0.690 0.689 |

### Accuracy / macro-F1 / cross-entropy on **feedback** (mean ± SD over 8 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.7637 ± 0.0166 | 0.7619 ± 0.0182 | 0.5031 ± 0.0083 | 0.758 0.766 0.789 0.773 0.750 0.750 0.742 0.781 |
| LLM only  T_K(θ0) | 0.6914 ± 0.0254 | 0.6807 ± 0.0326 | 0.5618 ± 0.0136 | 0.727 0.711 0.688 0.711 0.688 0.695 0.656 0.656 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.7881 ± 0.0147 | 0.7864 ± 0.0158 | 0.4704 ± 0.0102 | 0.781 0.797 0.797 0.805 0.773 0.805 0.766 0.781 |
| LLM → numerical  N_G(T_K(θ0)) | 0.7529 ± 0.0196 | 0.7510 ± 0.0215 | 0.5130 ± 0.0116 | 0.781 0.773 0.758 0.758 0.758 0.734 0.727 0.734 |
| Numerical → random sparse perturbation | 0.7627 ± 0.0172 | 0.7607 ± 0.0191 | 0.4989 ± 0.0094 | 0.750 0.766 0.789 0.773 0.750 0.750 0.742 0.781 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.9180 ± 0.0042 | 0.9179 ± 0.0042 | 0.1705 ± 0.0048 | 0.914 0.922 0.914 0.922 0.914 0.914 0.922 0.922 |
| Random sparse perturbation only (from θ0) | 0.5029 ± 0.0289 | 0.3533 ± 0.0382 | 0.6953 ± 0.0060 | 0.555 0.477 0.516 0.516 0.477 0.477 0.523 0.484 |
| θ0 (untrained) | 0.5000 ± 0.0251 | 0.3332 ± 0.0111 | 0.6966 ± 0.0060 | 0.523 0.477 0.523 0.523 0.477 0.477 0.523 0.477 |
| LLM only (matched K=2) | 0.6895 ± 0.0286 | 0.6784 ± 0.0363 | 0.5712 ± 0.0139 | 0.727 0.703 0.688 0.703 0.688 0.711 0.656 0.641 |
| LLM → numerical (matched K=2) | 0.7549 ± 0.0150 | 0.7533 ± 0.0168 | 0.5226 ± 0.0142 | 0.758 0.742 0.758 0.773 0.750 0.766 0.727 0.766 |

### Paired differences in accuracy on **dev** (seed-level; exploratory)

| Difference | mean | 95% t-CI | sign-flip p | +/− seeds | per seed |
|---|---|---|---|---|---|
| Delta_s = A(num_then_llm) - A(llm_then_num) | -0.0179 | [-0.0353, -0.0006] | 0.047 | 2/6 | -0.029 +0.007 -0.014 +0.013 -0.028 -0.052 -0.028 -0.014 |
| num_then_llm - num_only | +0.0014 | [-0.0016, +0.0045] | 0.336 | 5/3 | +0.002 -0.002 +0.002 +0.005 +0.005 -0.003 -0.002 +0.006 |
| llm_then_num - num_only | +0.0178 | [+0.0034, +0.0322] | 0.031 | 7/1 | +0.044 +0.009 +0.016 -0.011 +0.028 +0.029 +0.025 +0.003 |
| llm_only - num_only | -0.0034 | [-0.0113, +0.0044] | 0.391 | 2/5 | -0.001 +0.000 -0.013 -0.015 +0.001 +0.015 -0.007 -0.008 |
| num_then_llm - num_then_perturb | +0.0016 | [-0.0042, +0.0073] | 0.625 | 4/4 | -0.007 -0.002 +0.002 +0.005 +0.015 -0.003 -0.002 +0.006 |
| num_then_llm - num_continued_wallclock | +0.0275 | [+0.0179, +0.0372] | 0.008 | 8/0 | +0.028 +0.017 +0.032 +0.048 +0.032 +0.017 +0.013 +0.033 |
| llm_then_num_x1 - num_only_x1 | +0.0178 | [+0.0034, +0.0322] | 0.031 | 7/1 | +0.044 +0.009 +0.016 -0.011 +0.028 +0.029 +0.025 +0.003 |
| llm_then_num_x0.1 - num_only_x0.1 | +0.1554 | [+0.1308, +0.1800] | 0.008 | 8/0 | +0.167 +0.095 +0.159 +0.159 +0.174 +0.195 +0.155 +0.138 |
| llm_then_num_x0.01 - num_only_x0.01 | +0.1664 | [+0.1557, +0.1771] | 0.008 | 8/0 | +0.163 +0.178 +0.156 +0.157 +0.169 +0.188 +0.149 +0.172 |

### Corrected vs. newly introduced errors (summed over seeds)

| Transition | split | corrected | introduced | net | per seed (corrected/introduced) |
|---|---|---|---|---|---|
| num_only->num_then_llm | dev | 204 | 194 | +10 | 25/23 18/20 27/25 33/29 28/24 26/29 24/26 23/18 |
| num_only->num_then_perturb | dev | 48 | 49 | -1 | 23/15 0/0 0/0 0/0 25/34 0/0 0/0 0/0 |
| num_only->num_continued_wallclock | dev | 680 | 862 | -182 | 98/120 71/88 67/93 61/99 104/128 110/128 109/122 60/84 |
| theta0->llm_only | dev | 2340 | 1177 | +1163 | 332/196 259/96 261/125 271/134 313/167 336/170 243/113 325/176 |
| num_only->num_then_llm | feedback | 44 | 19 | +25 | 6/3 5/1 4/3 7/3 5/2 9/2 6/3 2/2 |
| num_only->num_then_perturb | feedback | 3 | 4 | -1 | 2/3 0/0 0/0 0/0 1/1 0/0 0/0 0/0 |
| num_only->num_continued_wallclock | feedback | 194 | 36 | +158 | 28/8 21/1 19/3 20/1 29/8 30/9 29/6 18/0 |
| theta0->llm_only | feedback | 359 | 163 | +196 | 50/24 44/14 32/11 35/11 57/30 57/29 27/10 57/34 |

### Compatibility: AdamW continuation of T_K(θ0) at m × lr (dev)

| m | acc: LLM-start | acc: random-start | retention of LLM-correct examples | random-start acc on those examples | agreement with T_K(θ0) | rel. param change |
|---|---|---|---|---|---|---|
| 1 | 0.6881 ± 0.0130 | 0.6703 ± 0.0081 | 0.914 | 0.810 | 0.865 | 0.110 |
| 0.1 | 0.6692 ± 0.0082 | 0.5138 ± 0.0243 | 0.970 | 0.519 | 0.957 | 0.013 |
| 0.01 | 0.6664 ± 0.0068 | 0.5000 ± 0.0098 | 0.980 | 0.497 | 0.974 | 0.001 |

### Cost accounting (per seed, mean)

| Item | LLM-only trajectory | Num→LLM trajectory |
|---|---|---|
| rounds | 3.00 | 2.00 |
| accepted | 2.62 | 1.75 |
| rejected | 0.38 | 0.25 |
| invalid | 0.00 | 0.00 |
| params_changed_accepted | 4,605.00 | 814.00 |
| editor_input_tokens | 91,781.38 | 61,009.25 |
| editor_output_tokens | 44,389.50 | 35,626.00 |
| editor_thinking_tokens | 38,958.25 | 32,817.75 |
| editor_cost_usd | 0.93 | 0.72 |
| editor_wall_s | 276.97 | 222.55 |
| target_forward_examples | 768.00 | 512.00 |
| backward_steps | 0.00 | 0.00 |

Numerical phase N_G: 1000 backward steps, 64,000 forward examples, 0.096s wall per 1k steps on CPU. Continued-AdamW control ran 50,000 steps (cap binding in 8/8 seeds; wall-clock budget 223s). Perturbation control accepted 0.2/2 candidates on average.
Total editor cost for the phase: $13.19.