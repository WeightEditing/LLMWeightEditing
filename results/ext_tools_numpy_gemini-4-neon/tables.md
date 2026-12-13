
### Accuracy / macro-F1 / cross-entropy on **dev** (mean ± SD over 3 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.6716 ± 0.0024 | 0.6689 ± 0.0026 | 0.5914 ± 0.0010 | 0.671 0.674 0.670 |
| LLM only  T_K(θ0) | 0.6686 ± 0.0109 | 0.6662 ± 0.0108 | 0.5988 ± 0.0053 | 0.662 0.681 0.663 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.6743 ± 0.0053 | 0.6700 ± 0.0069 | 0.5793 ± 0.0012 | 0.679 0.669 0.675 |
| LLM → numerical  N_G(T_K(θ0)) | 0.6751 ± 0.0120 | 0.6740 ± 0.0129 | 0.5800 ± 0.0057 | 0.687 0.663 0.675 |
| Numerical → random sparse perturbation | 0.6716 ± 0.0024 | 0.6689 ± 0.0026 | 0.5914 ± 0.0010 | 0.671 0.674 0.670 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.6533 ± 0.0173 | 0.6532 ± 0.0173 | 1.4584 ± 0.1296 | 0.655 0.670 0.635 |
| Random sparse perturbation only (from θ0) | 0.4885 ± 0.0040 | 0.3295 ± 0.0004 | 0.7010 ± 0.0035 | 0.484 0.491 0.491 |
| θ0 (untrained) | 0.4908 ± 0.0000 | 0.3292 ± 0.0000 | 0.7005 ± 0.0047 | 0.491 0.491 0.491 |
| LLM only (matched K=2) | 0.6728 ± 0.0123 | 0.6704 ± 0.0118 | 0.5970 ± 0.0024 | 0.665 0.687 0.666 |
| LLM → numerical (matched K=2) | 0.6793 ± 0.0081 | 0.6782 ± 0.0088 | 0.5761 ± 0.0044 | 0.678 0.672 0.688 |

### Accuracy / macro-F1 / cross-entropy on **feedback** (mean ± SD over 3 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.7266 ± 0.0078 | 0.7227 ± 0.0084 | 0.5378 ± 0.0035 | 0.727 0.719 0.734 |
| LLM only  T_K(θ0) | 0.6719 ± 0.0234 | 0.6617 ± 0.0317 | 0.5577 ± 0.0065 | 0.648 0.695 0.672 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.7344 ± 0.0234 | 0.7301 ± 0.0243 | 0.5157 ± 0.0072 | 0.758 0.711 0.734 |
| LLM → numerical  N_G(T_K(θ0)) | 0.7526 ± 0.0163 | 0.7480 ± 0.0199 | 0.5059 ± 0.0108 | 0.766 0.758 0.734 |
| Numerical → random sparse perturbation | 0.7266 ± 0.0078 | 0.7227 ± 0.0084 | 0.5378 ± 0.0035 | 0.727 0.719 0.734 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.9010 ± 0.0119 | 0.9010 ± 0.0119 | 0.2125 ± 0.0063 | 0.914 0.898 0.891 |
| Random sparse perturbation only (from θ0) | 0.4766 ± 0.0000 | 0.3228 ± 0.0000 | 0.7023 ± 0.0046 | 0.477 0.477 0.477 |
| θ0 (untrained) | 0.4766 ± 0.0000 | 0.3228 ± 0.0000 | 0.7031 ± 0.0054 | 0.477 0.477 0.477 |
| LLM only (matched K=2) | 0.6771 ± 0.0163 | 0.6671 ± 0.0247 | 0.5790 ± 0.0070 | 0.664 0.695 0.672 |
| LLM → numerical (matched K=2) | 0.7500 ± 0.0000 | 0.7456 ± 0.0033 | 0.5262 ± 0.0101 | 0.750 0.750 0.750 |

### Paired differences in accuracy on **dev** (seed-level; exploratory)

| Difference | mean | 95% t-CI | sign-flip p | +/− seeds | per seed |
|---|---|---|---|---|---|
| Delta_s = A(num_then_llm) - A(llm_then_num) | -0.0050 | [-0.0224, +0.0124] | 0.500 | 1/2 | +0.001 -0.003 -0.013 |
| num_then_llm - num_only | +0.0027 | [-0.0156, +0.0210] | 0.750 | 2/1 | +0.008 -0.006 +0.006 |
| llm_then_num - num_only | +0.0034 | [-0.0311, +0.0380] | 0.750 | 2/1 | +0.016 -0.011 +0.006 |
| llm_only - num_only | -0.0031 | [-0.0246, +0.0185] | 0.750 | 1/2 | -0.009 +0.007 -0.007 |
| num_then_llm - num_then_perturb | +0.0027 | [-0.0156, +0.0210] | 0.750 | 2/1 | +0.008 -0.006 +0.006 |
| num_then_llm - num_continued_wallclock | +0.0210 | [-0.0307, +0.0727] | 0.500 | 2/1 | +0.024 -0.001 +0.040 |
| llm_then_num_x1 - num_only_x1 | +0.0034 | [-0.0311, +0.0380] | 0.750 | 2/1 | +0.016 -0.011 +0.006 |
| llm_then_num_x0.1 - num_only_x0.1 | +0.1728 | [+0.1584, +0.1871] | 0.250 | 3/0 | +0.172 +0.179 +0.167 |
| llm_then_num_x0.01 - num_only_x0.01 | +0.1735 | [+0.1595, +0.1876] | 0.250 | 3/0 | +0.170 +0.180 +0.171 |

### Corrected vs. newly introduced errors (summed over seeds)

| Transition | split | corrected | introduced | net | per seed (corrected/introduced) |
|---|---|---|---|---|---|
| num_only->num_then_llm | dev | 82 | 75 | +7 | 17/10 30/35 35/30 |
| num_only->num_then_perturb | dev | 0 | 0 | +0 | 0/0 0/0 0/0 |
| num_only->num_continued_wallclock | dev | 278 | 326 | -48 | 93/107 96/100 89/119 |
| theta0->llm_only | dev | 907 | 442 | +465 | 325/176 258/92 324/174 |
| num_only->num_then_llm | feedback | 13 | 10 | +3 | 6/2 3/4 4/4 |
| num_only->num_then_perturb | feedback | 0 | 0 | +0 | 0/0 0/0 0/0 |
| num_only->num_continued_wallclock | feedback | 89 | 22 | +67 | 32/8 30/7 27/7 |
| theta0->llm_only | feedback | 154 | 79 | +75 | 55/33 43/15 56/31 |

### Compatibility: AdamW continuation of T_K(θ0) at m × lr (dev)

| m | acc: LLM-start | acc: random-start | retention of LLM-correct examples | random-start acc on those examples | agreement with T_K(θ0) | rel. param change |
|---|---|---|---|---|---|---|
| 1 | 0.6751 ± 0.0120 | 0.6716 ± 0.0024 | 0.884 | 0.818 | 0.838 | 0.062 |
| 0.1 | 0.6644 ± 0.0058 | 0.4916 ± 0.0013 | 0.945 | 0.482 | 0.929 | 0.007 |
| 0.01 | 0.6644 ± 0.0057 | 0.4908 ± 0.0000 | 0.962 | 0.481 | 0.953 | 0.001 |

### Cost accounting (per seed, mean)

| Item | LLM-only trajectory | Num→LLM trajectory |
|---|---|---|
| rounds | 3.00 | 2.00 |
| accepted | 2.67 | 1.67 |
| rejected | 0.33 | 0.33 |
| invalid | 0.00 | 0.00 |
| params_changed_accepted | 4,437.67 | 1,376.67 |
| editor_input_tokens | 1,054,461.00 | 855,157.00 |
| editor_output_tokens | 76,692.00 | 44,030.33 |
| editor_thinking_tokens | 39,863.33 | 29,667.67 |
| editor_cost_usd | 1.82 | 1.14 |
| editor_wall_s | 537.33 | 347.04 |
| target_forward_examples | 768.00 | 512.00 |
| backward_steps | 0.00 | 0.00 |

Numerical phase N_G: 1000 backward steps, 64,000 forward examples, 0.074s wall per 1k steps on CPU. Continued-AdamW control ran 50,000 steps (cap binding in 3/3 seeds; wall-clock budget 347s). Perturbation control accepted 0.0/2 candidates on average.
Total editor cost for the phase: $8.89.