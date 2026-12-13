
### Accuracy / macro-F1 / cross-entropy on **dev** (mean ± SD over 5 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.6743 ± 0.0039 | 0.6707 ± 0.0041 | 0.6124 ± 0.0006 | 0.678 0.673 0.670 0.679 0.672 |
| LLM only  T_K(θ0) | 0.6784 ± 0.0045 | 0.6766 ± 0.0049 | 0.6027 ± 0.0068 | 0.685 0.678 0.679 0.679 0.672 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.6718 ± 0.0034 | 0.6689 ± 0.0040 | 0.5792 ± 0.0032 | 0.671 0.678 0.671 0.670 0.670 |
| LLM → numerical  N_G(T_K(θ0)) | 0.6901 ± 0.0080 | 0.6889 ± 0.0087 | 0.5853 ± 0.0049 | 0.683 0.693 0.680 0.697 0.697 |
| Numerical → random sparse perturbation | 0.6718 ± 0.0039 | 0.6686 ± 0.0046 | 0.6133 ± 0.0016 | 0.673 0.671 0.670 0.678 0.667 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.6654 ± 0.0063 | 0.6620 ± 0.0079 | 0.7573 ± 0.0001 | 0.663 0.663 0.662 0.677 0.663 |
| Random sparse perturbation only (from θ0) | 0.5055 ± 0.0286 | 0.4637 ± 0.0598 | 0.6974 ± 0.0059 | 0.474 0.531 0.489 0.540 0.494 |
| θ0 (untrained) | 0.5030 ± 0.0279 | 0.4434 ± 0.0859 | 0.6937 ± 0.0019 | 0.470 0.510 0.493 0.546 0.495 |
| LLM only (matched K=2) | 0.6794 ± 0.0060 | 0.6775 ± 0.0065 | 0.5897 ± 0.0050 | 0.685 0.673 0.686 0.680 0.673 |
| LLM → numerical (matched K=2) | 0.6924 ± 0.0067 | 0.6912 ± 0.0076 | 0.5755 ± 0.0025 | 0.690 0.698 0.682 0.693 0.698 |

### Accuracy / macro-F1 / cross-entropy on **feedback** (mean ± SD over 5 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.6969 ± 0.0065 | 0.6886 ± 0.0074 | 0.5914 ± 0.0012 | 0.703 0.695 0.695 0.688 0.703 |
| LLM only  T_K(θ0) | 0.6844 ± 0.0043 | 0.6833 ± 0.0048 | 0.5207 ± 0.0112 | 0.688 0.680 0.680 0.688 0.688 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.7141 ± 0.0171 | 0.7089 ± 0.0176 | 0.5195 ± 0.0159 | 0.734 0.711 0.719 0.688 0.719 |
| LLM → numerical  N_G(T_K(θ0)) | 0.7500 ± 0.0146 | 0.7476 ± 0.0151 | 0.5003 ± 0.0081 | 0.750 0.734 0.750 0.742 0.773 |
| Numerical → random sparse perturbation | 0.6953 ± 0.0055 | 0.6872 ± 0.0063 | 0.5886 ± 0.0043 | 0.703 0.695 0.695 0.688 0.695 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.7422 ± 0.0096 | 0.7386 ± 0.0113 | 0.4975 ± 0.0001 | 0.742 0.742 0.734 0.758 0.734 |
| Random sparse perturbation only (from θ0) | 0.5094 ± 0.0606 | 0.4663 ± 0.0822 | 0.6857 ± 0.0077 | 0.461 0.609 0.461 0.508 0.508 |
| θ0 (untrained) | 0.4875 ± 0.0257 | 0.4232 ± 0.0891 | 0.6934 ± 0.0034 | 0.461 0.516 0.461 0.492 0.508 |
| LLM only (matched K=2) | 0.6813 ± 0.0086 | 0.6801 ± 0.0092 | 0.5486 ± 0.0097 | 0.688 0.672 0.672 0.688 0.688 |
| LLM → numerical (matched K=2) | 0.7375 ± 0.0171 | 0.7350 ± 0.0184 | 0.5206 ± 0.0069 | 0.727 0.727 0.727 0.742 0.766 |

### Paired differences in accuracy on **dev** (seed-level; exploratory)

| Difference | mean | 95% t-CI | sign-flip p | +/− seeds | per seed |
|---|---|---|---|---|---|
| Delta_s = A(num_then_llm) - A(llm_then_num) | -0.0206 | [-0.0284, -0.0129] | 0.062 | 0/5 | -0.019 -0.021 -0.011 -0.023 -0.029 |
| num_then_llm - num_only | -0.0025 | [-0.0095, +0.0045] | 0.375 | 2/3 | -0.007 +0.005 +0.001 -0.009 -0.002 |
| llm_then_num - num_only | +0.0158 | [+0.0062, +0.0255] | 0.062 | 5/0 | +0.006 +0.019 +0.010 +0.018 +0.025 |
| llm_only - num_only | +0.0041 | [-0.0010, +0.0092] | 0.250 | 3/0 | +0.007 +0.005 +0.009 +0.000 +0.000 |
| num_then_llm - num_then_perturb | -0.0000 | [-0.0069, +0.0069] | 1.000 | 3/2 | -0.002 +0.007 +0.001 -0.008 +0.002 |
| num_then_llm - num_continued_wallclock | +0.0064 | [-0.0036, +0.0164] | 0.188 | 4/1 | +0.008 +0.015 +0.009 -0.007 +0.007 |
| llm_then_num_x1 - num_only_x1 | +0.0158 | [+0.0062, +0.0255] | 0.062 | 5/0 | +0.006 +0.019 +0.010 +0.018 +0.025 |
| llm_then_num_x0.1 - num_only_x0.1 | +0.0569 | [+0.0284, +0.0854] | 0.062 | 5/0 | +0.054 +0.089 +0.032 +0.040 +0.069 |
| llm_then_num_x0.01 - num_only_x0.01 | +0.1553 | [+0.1258, +0.1847] | 0.062 | 5/0 | +0.174 +0.161 +0.178 +0.120 +0.143 |

### Corrected vs. newly introduced errors (summed over seeds)

| Transition | split | corrected | introduced | net | per seed (corrected/introduced) |
|---|---|---|---|---|---|
| num_only->num_then_llm | dev | 128 | 139 | -11 | 28/34 16/12 33/32 24/32 27/29 |
| num_only->num_then_perturb | dev | 18 | 29 | -11 | 2/6 6/8 0/0 9/10 1/5 |
| num_only->num_continued_wallclock | dev | 217 | 256 | -39 | 37/50 38/47 36/43 70/72 36/44 |
| theta0->llm_only | dev | 1448 | 683 | +765 | 303/116 324/178 273/111 252/136 296/142 |
| num_only->num_then_llm | feedback | 24 | 13 | +11 | 6/2 4/2 6/3 3/3 5/3 |
| num_only->num_then_perturb | feedback | 0 | 1 | -1 | 0/0 0/0 0/0 0/0 0/1 |
| num_only->num_continued_wallclock | feedback | 55 | 26 | +29 | 10/5 9/3 9/4 19/10 8/4 |
| theta0->llm_only | feedback | 224 | 98 | +126 | 45/16 50/29 42/14 43/18 44/21 |

### Compatibility: AdamW continuation of T_K(θ0) at m × lr (dev)

| m | acc: LLM-start | acc: random-start | retention of LLM-correct examples | random-start acc on those examples | agreement with T_K(θ0) | rel. param change |
|---|---|---|---|---|---|---|
| 1 | 0.6901 ± 0.0080 | 0.6743 ± 0.0039 | 0.883 | 0.771 | 0.830 | 0.235 |
| 0.1 | 0.6775 ± 0.0022 | 0.6206 ± 0.0229 | 0.891 | 0.669 | 0.853 | 0.027 |
| 0.01 | 0.6764 ± 0.0027 | 0.5211 ± 0.0256 | 0.891 | 0.522 | 0.854 | 0.003 |

### Cost accounting (per seed, mean)

| Item | LLM-only trajectory | Num→LLM trajectory |
|---|---|---|
| rounds | 3.00 | 2.00 |
| accepted | 3.00 | 2.00 |
| rejected | 0.00 | 0.00 |
| invalid | 0.00 | 0.00 |
| params_changed_accepted | 990.40 | 876.00 |
| editor_input_tokens | 20,614.60 | 13,630.20 |
| editor_output_tokens | 31,667.80 | 25,477.20 |
| editor_thinking_tokens | 25,457.80 | 22,709.00 |
| editor_cost_usd | 0.54 | 0.42 |
| editor_wall_s | 197.12 | 154.48 |
| target_forward_examples | 768.00 | 512.00 |
| backward_steps | 0.00 | 0.00 |

Numerical phase N_G: 1000 backward steps, 64,000 forward examples, 0.048s wall per 1k steps on CPU. Continued-AdamW control ran 50,000 steps (cap binding in 5/5 seeds; wall-clock budget 154s). Perturbation control accepted 1.0/2 candidates on average.
Total editor cost for the phase: $4.80.