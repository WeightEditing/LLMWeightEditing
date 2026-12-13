
### Accuracy / macro-F1 / cross-entropy on **dev** (mean ± SD over 8 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.6802 ± 0.0077 | 0.6788 ± 0.0091 | 0.6043 ± 0.0118 | 0.673 0.693 0.688 0.680 0.673 0.675 0.686 0.673 |
| LLM only  T_K(θ0) | 0.6919 ± 0.0082 | 0.6884 ± 0.0086 | 0.5716 ± 0.0110 | 0.683 0.692 0.702 0.688 0.693 0.685 0.706 0.687 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.6921 ± 0.0146 | 0.6885 ± 0.0176 | 0.5771 ± 0.0099 | 0.666 0.686 0.704 0.685 0.690 0.689 0.713 0.703 |
| LLM → numerical  N_G(T_K(θ0)) | 0.7189 ± 0.0114 | 0.7188 ± 0.0115 | 0.5798 ± 0.0670 | 0.709 0.725 0.729 0.698 0.722 0.721 0.733 0.713 |
| Numerical → random sparse perturbation | 0.6790 ± 0.0075 | 0.6774 ± 0.0087 | 0.6043 ± 0.0122 | 0.673 0.693 0.688 0.680 0.673 0.677 0.675 0.673 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.6593 ± 0.0124 | 0.6587 ± 0.0130 | 8.8739 ± 0.7933 | 0.663 0.642 0.664 0.646 0.656 0.664 0.657 0.682 |
| Random sparse perturbation only (from θ0) | 0.5007 ± 0.0154 | 0.3780 ± 0.0610 | 0.6977 ± 0.0058 | 0.491 0.509 0.481 0.519 0.509 0.509 0.509 0.478 |
| θ0 (untrained) | 0.5079 ± 0.0120 | 0.3717 ± 0.0707 | 0.6988 ± 0.0092 | 0.491 0.509 0.491 0.524 0.509 0.509 0.509 0.521 |
| LLM only (matched K=2) | 0.6899 ± 0.0069 | 0.6868 ± 0.0075 | 0.5708 ± 0.0094 | 0.683 0.689 0.702 0.685 0.687 0.687 0.700 0.687 |
| LLM → numerical (matched K=2) | 0.7129 ± 0.0169 | 0.7127 ± 0.0171 | 0.5786 ± 0.0696 | 0.709 0.714 0.729 0.674 0.717 0.724 0.722 0.713 |

### Accuracy / macro-F1 / cross-entropy on **feedback** (mean ± SD over 8 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.7754 ± 0.0199 | 0.7737 ± 0.0204 | 0.5463 ± 0.0223 | 0.781 0.781 0.789 0.797 0.750 0.797 0.750 0.758 |
| LLM only  T_K(θ0) | 0.7090 ± 0.0166 | 0.7047 ± 0.0201 | 0.5489 ± 0.0178 | 0.727 0.680 0.703 0.719 0.695 0.727 0.703 0.719 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.7881 ± 0.0223 | 0.7849 ± 0.0243 | 0.4661 ± 0.0250 | 0.758 0.828 0.789 0.797 0.766 0.773 0.797 0.797 |
| LLM → numerical  N_G(T_K(θ0)) | 0.8223 ± 0.0519 | 0.8221 ± 0.0520 | 0.3997 ± 0.0860 | 0.797 0.797 0.859 0.938 0.805 0.805 0.781 0.797 |
| Numerical → random sparse perturbation | 0.7773 ± 0.0162 | 0.7755 ± 0.0170 | 0.5460 ± 0.0223 | 0.781 0.781 0.789 0.797 0.750 0.789 0.773 0.758 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.9697 ± 0.0050 | 0.9697 ± 0.0050 | 0.0545 ± 0.0063 | 0.961 0.969 0.977 0.969 0.969 0.969 0.969 0.977 |
| Random sparse perturbation only (from θ0) | 0.5225 ± 0.0338 | 0.4040 ± 0.0902 | 0.6957 ± 0.0070 | 0.477 0.523 0.477 0.547 0.531 0.523 0.523 0.578 |
| θ0 (untrained) | 0.5293 ± 0.0459 | 0.3924 ± 0.1059 | 0.6978 ± 0.0112 | 0.477 0.523 0.484 0.625 0.523 0.523 0.523 0.555 |
| LLM only (matched K=2) | 0.7158 ± 0.0118 | 0.7132 ± 0.0125 | 0.5560 ± 0.0176 | 0.727 0.727 0.703 0.727 0.695 0.719 0.711 0.719 |
| LLM → numerical (matched K=2) | 0.8193 ± 0.0537 | 0.8190 ± 0.0539 | 0.4095 ± 0.0956 | 0.797 0.797 0.859 0.938 0.797 0.797 0.773 0.797 |

### Paired differences in accuracy on **dev** (seed-level; exploratory)

| Difference | mean | 95% t-CI | sign-flip p | +/− seeds | per seed |
|---|---|---|---|---|---|
| Delta_s = A(num_then_llm) - A(llm_then_num) | -0.0208 | [-0.0348, -0.0067] | 0.031 | 1/7 | -0.042 -0.029 -0.025 +0.010 -0.026 -0.034 -0.009 -0.010 |
| num_then_llm - num_only | +0.0119 | [+0.0002, +0.0236] | 0.062 | 6/2 | -0.007 -0.007 +0.016 +0.005 +0.017 +0.014 +0.028 +0.030 |
| llm_then_num - num_only | +0.0387 | [+0.0303, +0.0471] | 0.008 | 8/0 | +0.036 +0.032 +0.041 +0.018 +0.049 +0.046 +0.047 +0.040 |
| llm_only - num_only | +0.0118 | [+0.0060, +0.0175] | 0.016 | 7/1 | +0.010 -0.001 +0.014 +0.008 +0.019 +0.009 +0.021 +0.014 |
| num_then_llm - num_then_perturb | +0.0130 | [-0.0003, +0.0264] | 0.062 | 6/2 | -0.007 -0.007 +0.016 +0.005 +0.017 +0.013 +0.038 +0.030 |
| num_then_llm - num_continued_wallclock | +0.0328 | [+0.0193, +0.0463] | 0.008 | 8/0 | +0.003 +0.044 +0.040 +0.039 +0.034 +0.025 +0.056 +0.021 |
| llm_then_num_x1 - num_only_x1 | +0.0387 | [+0.0303, +0.0471] | 0.008 | 8/0 | +0.036 +0.032 +0.041 +0.018 +0.049 +0.046 +0.047 +0.040 |
| llm_then_num_x0.1 - num_only_x0.1 | +0.1938 | [+0.1736, +0.2140] | 0.008 | 8/0 | +0.198 +0.188 +0.245 +0.183 +0.189 +0.178 +0.204 +0.164 |
| llm_then_num_x0.01 - num_only_x0.01 | +0.1895 | [+0.1727, +0.2064] | 0.008 | 8/0 | +0.190 +0.182 +0.231 +0.167 +0.173 +0.177 +0.203 +0.193 |

### Corrected vs. newly introduced errors (summed over seeds)

| Transition | split | corrected | introduced | net | per seed (corrected/introduced) |
|---|---|---|---|---|---|
| num_only->num_then_llm | dev | 326 | 243 | +83 | 48/54 56/62 27/13 10/6 24/9 30/18 62/38 69/43 |
| num_only->num_then_perturb | dev | 47 | 55 | -8 | 0/0 0/0 0/0 0/0 0/0 29/28 18/27 0/0 |
| num_only->num_continued_wallclock | dev | 927 | 1073 | -146 | 122/131 98/142 110/131 121/151 136/151 113/123 116/141 111/103 |
| theta0->llm_only | dev | 2440 | 1156 | +1284 | 269/101 233/74 263/79 309/166 352/192 337/184 345/173 332/187 |
| num_only->num_then_llm | feedback | 50 | 37 | +13 | 3/6 13/7 4/4 1/1 3/1 2/5 13/7 11/6 |
| num_only->num_then_perturb | feedback | 7 | 5 | +2 | 0/0 0/0 0/0 0/0 0/0 1/2 6/3 0/0 |
| num_only->num_continued_wallclock | feedback | 214 | 15 | +199 | 27/4 25/1 25/1 23/1 30/2 24/2 30/2 30/2 |
| theta0->llm_only | feedback | 350 | 166 | +184 | 43/11 30/10 37/9 36/24 51/29 53/27 50/27 50/29 |

### Compatibility: AdamW continuation of T_K(θ0) at m × lr (dev)

| m | acc: LLM-start | acc: random-start | retention of LLM-correct examples | random-start acc on those examples | agreement with T_K(θ0) | rel. param change |
|---|---|---|---|---|---|---|
| 1 | 0.7189 ± 0.0114 | 0.6802 ± 0.0077 | 0.889 | 0.767 | 0.819 | 0.148 |
| 0.1 | 0.7014 ± 0.0134 | 0.5076 ± 0.0158 | 0.965 | 0.487 | 0.942 | 0.016 |
| 0.01 | 0.6967 ± 0.0158 | 0.5072 ± 0.0107 | 0.950 | 0.494 | 0.926 | 0.002 |

### Cost accounting (per seed, mean)

| Item | LLM-only trajectory | Num→LLM trajectory |
|---|---|---|
| rounds | 3.00 | 2.00 |
| accepted | 2.50 | 2.00 |
| rejected | 0.38 | 0.00 |
| invalid | 0.12 | 0.00 |
| params_changed_accepted | 5,733.38 | 812.00 |
| editor_input_tokens | 123,108.75 | 81,642.38 |
| editor_output_tokens | 54,257.75 | 42,409.88 |
| editor_thinking_tokens | 47,755.62 | 38,442.62 |
| editor_cost_usd | 1.18 | 0.88 |
| editor_wall_s | 338.88 | 251.33 |
| target_forward_examples | 768.00 | 512.00 |
| backward_steps | 0.00 | 0.00 |

Numerical phase N_G: 1000 backward steps, 64,000 forward examples, 0.479s wall per 1k steps on CPU. Continued-AdamW control ran 50,000 steps (cap binding in 8/8 seeds; wall-clock budget 251s). Perturbation control accepted 0.2/2 candidates on average.
Total editor cost for the phase: $16.51.