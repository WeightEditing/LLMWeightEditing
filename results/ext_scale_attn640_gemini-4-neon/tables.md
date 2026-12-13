
### Accuracy / macro-F1 / cross-entropy on **dev** (mean ± SD over 5 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.6814 ± 0.0088 | 0.6796 ± 0.0108 | 0.6068 ± 0.0110 | 0.673 0.693 0.688 0.680 0.673 |
| LLM only  T_K(θ0) | 0.6915 ± 0.0068 | 0.6878 ± 0.0067 | 0.5685 ± 0.0104 | 0.683 0.692 0.702 0.688 0.693 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.6862 ± 0.0136 | 0.6824 ± 0.0183 | 0.5809 ± 0.0096 | 0.666 0.686 0.704 0.685 0.690 |
| LLM → numerical  N_G(T_K(θ0)) | 0.7167 ± 0.0128 | 0.7166 ± 0.0129 | 0.5969 ± 0.0828 | 0.709 0.725 0.729 0.698 0.722 |
| Numerical → random sparse perturbation | 0.6814 ± 0.0088 | 0.6796 ± 0.0108 | 0.6068 ± 0.0110 | 0.673 0.693 0.688 0.680 0.673 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.6541 ± 0.0099 | 0.6534 ± 0.0107 | 8.8507 ± 1.0251 | 0.663 0.642 0.664 0.646 0.656 |
| Random sparse perturbation only (from θ0) | 0.5018 ± 0.0158 | 0.3811 ± 0.0677 | 0.6967 ± 0.0066 | 0.491 0.509 0.481 0.519 0.509 |
| θ0 (untrained) | 0.5048 ± 0.0141 | 0.3707 ± 0.0826 | 0.6989 ± 0.0116 | 0.491 0.509 0.491 0.524 0.509 |
| LLM only (matched K=2) | 0.6892 ± 0.0074 | 0.6861 ± 0.0074 | 0.5662 ± 0.0078 | 0.683 0.689 0.702 0.685 0.687 |
| LLM → numerical (matched K=2) | 0.7087 ± 0.0207 | 0.7085 ± 0.0209 | 0.5971 ± 0.0856 | 0.709 0.714 0.729 0.674 0.717 |

### Accuracy / macro-F1 / cross-entropy on **feedback** (mean ± SD over 5 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.7797 ± 0.0178 | 0.7777 ± 0.0191 | 0.5509 ± 0.0203 | 0.781 0.781 0.789 0.797 0.750 |
| LLM only  T_K(θ0) | 0.7047 ± 0.0187 | 0.6995 ± 0.0235 | 0.5434 ± 0.0174 | 0.727 0.680 0.703 0.719 0.695 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.7875 ± 0.0278 | 0.7842 ± 0.0308 | 0.4641 ± 0.0240 | 0.758 0.828 0.789 0.797 0.766 |
| LLM → numerical  N_G(T_K(θ0)) | 0.8391 ± 0.0609 | 0.8388 ± 0.0611 | 0.3780 ± 0.1066 | 0.797 0.797 0.859 0.938 0.805 |
| Numerical → random sparse perturbation | 0.7797 ± 0.0178 | 0.7777 ± 0.0191 | 0.5509 ± 0.0203 | 0.781 0.781 0.789 0.797 0.750 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.9688 ± 0.0055 | 0.9687 ± 0.0055 | 0.0564 ± 0.0076 | 0.961 0.969 0.977 0.969 0.969 |
| Random sparse perturbation only (from θ0) | 0.5109 ± 0.0325 | 0.4005 ± 0.0874 | 0.6959 ± 0.0087 | 0.477 0.523 0.477 0.547 0.531 |
| θ0 (untrained) | 0.5266 ± 0.0591 | 0.3947 ± 0.1288 | 0.6992 ± 0.0143 | 0.477 0.523 0.484 0.625 0.523 |
| LLM only (matched K=2) | 0.7156 ± 0.0152 | 0.7129 ± 0.0164 | 0.5506 ± 0.0183 | 0.727 0.727 0.703 0.727 0.695 |
| LLM → numerical (matched K=2) | 0.8375 ± 0.0621 | 0.8372 ± 0.0623 | 0.3799 ± 0.1111 | 0.797 0.797 0.859 0.938 0.797 |

### Paired differences in accuracy on **dev** (seed-level; exploratory)

| Difference | mean | 95% t-CI | sign-flip p | +/− seeds | per seed |
|---|---|---|---|---|---|
| Delta_s = A(num_then_llm) - A(llm_then_num) | -0.0225 | [-0.0468, +0.0018] | 0.125 | 1/4 | -0.042 -0.029 -0.025 +0.010 -0.026 |
| num_then_llm - num_only | +0.0048 | [-0.0098, +0.0194] | 0.438 | 3/2 | -0.007 -0.007 +0.016 +0.005 +0.017 |
| llm_then_num - num_only | +0.0353 | [+0.0210, +0.0496] | 0.062 | 5/0 | +0.036 +0.032 +0.041 +0.018 +0.049 |
| llm_only - num_only | +0.0101 | [+0.0006, +0.0196] | 0.125 | 4/1 | +0.010 -0.001 +0.014 +0.008 +0.019 |
| num_then_llm - num_then_perturb | +0.0048 | [-0.0098, +0.0194] | 0.438 | 3/2 | -0.007 -0.007 +0.016 +0.005 +0.017 |
| num_then_llm - num_continued_wallclock | +0.0321 | [+0.0118, +0.0524] | 0.062 | 5/0 | +0.003 +0.044 +0.040 +0.039 +0.034 |
| llm_then_num_x1 - num_only_x1 | +0.0353 | [+0.0210, +0.0496] | 0.062 | 5/0 | +0.036 +0.032 +0.041 +0.018 +0.049 |
| llm_then_num_x0.1 - num_only_x0.1 | +0.2009 | [+0.1693, +0.2325] | 0.062 | 5/0 | +0.198 +0.188 +0.245 +0.183 +0.189 |
| llm_then_num_x0.01 - num_only_x0.01 | +0.1888 | [+0.1578, +0.2197] | 0.062 | 5/0 | +0.190 +0.182 +0.231 +0.167 +0.173 |

### Corrected vs. newly introduced errors (summed over seeds)

| Transition | split | corrected | introduced | net | per seed (corrected/introduced) |
|---|---|---|---|---|---|
| num_only->num_then_llm | dev | 165 | 144 | +21 | 48/54 56/62 27/13 10/6 24/9 |
| num_only->num_then_perturb | dev | 0 | 0 | +0 | 0/0 0/0 0/0 0/0 0/0 |
| num_only->num_continued_wallclock | dev | 587 | 706 | -119 | 122/131 98/142 110/131 121/151 136/151 |
| theta0->llm_only | dev | 1426 | 612 | +814 | 269/101 233/74 263/79 309/166 352/192 |
| num_only->num_then_llm | feedback | 24 | 19 | +5 | 3/6 13/7 4/4 1/1 3/1 |
| num_only->num_then_perturb | feedback | 0 | 0 | +0 | 0/0 0/0 0/0 0/0 0/0 |
| num_only->num_continued_wallclock | feedback | 130 | 9 | +121 | 27/4 25/1 25/1 23/1 30/2 |
| theta0->llm_only | feedback | 197 | 83 | +114 | 43/11 30/10 37/9 36/24 51/29 |

### Compatibility: AdamW continuation of T_K(θ0) at m × lr (dev)

| m | acc: LLM-start | acc: random-start | retention of LLM-correct examples | random-start acc on those examples | agreement with T_K(θ0) | rel. param change |
|---|---|---|---|---|---|---|
| 1 | 0.7167 ± 0.0128 | 0.6814 ± 0.0088 | 0.872 | 0.761 | 0.798 | 0.110 |
| 0.1 | 0.7023 ± 0.0150 | 0.5014 ± 0.0138 | 0.954 | 0.511 | 0.925 | 0.012 |
| 0.01 | 0.6931 ± 0.0169 | 0.5044 ± 0.0127 | 0.930 | 0.527 | 0.902 | 0.001 |

### Cost accounting (per seed, mean)

| Item | LLM-only trajectory | Num→LLM trajectory |
|---|---|---|
| rounds | 3.00 | 2.00 |
| accepted | 2.40 | 2.00 |
| rejected | 0.40 | 0.00 |
| invalid | 0.20 | 0.00 |
| params_changed_accepted | 5,735.20 | 549.80 |
| editor_input_tokens | 123,130.20 | 81,615.80 |
| editor_output_tokens | 55,263.60 | 42,979.40 |
| editor_thinking_tokens | 48,945.80 | 38,887.40 |
| editor_cost_usd | 1.20 | 0.89 |
| editor_wall_s | 345.74 | 253.44 |
| target_forward_examples | 768.00 | 512.00 |
| backward_steps | 0.00 | 0.00 |

Numerical phase N_G: 1000 backward steps, 64,000 forward examples, 0.466s wall per 1k steps on CPU. Continued-AdamW control ran 50,000 steps (cap binding in 5/5 seeds; wall-clock budget 253s). Perturbation control accepted 0.0/2 candidates on average.
Total editor cost for the phase: $10.44.