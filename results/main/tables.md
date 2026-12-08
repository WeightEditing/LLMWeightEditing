
### Accuracy / macro-F1 / cross-entropy on **test** (mean ± SD over 5 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.6523 ± 0.0019 | 0.6510 ± 0.0019 | 0.6056 ± 0.0011 | 0.651 0.653 0.650 0.655 0.652 |
| LLM only  T_K(θ0) | 0.6261 ± 0.0137 | 0.6214 ± 0.0131 | 0.6265 ± 0.0115 | 0.619 0.647 0.615 0.616 0.633 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.6521 ± 0.0046 | 0.6501 ± 0.0048 | 0.6075 ± 0.0060 | 0.651 0.656 0.651 0.645 0.657 |
| LLM → numerical  N_G(T_K(θ0)) | 0.6624 ± 0.0032 | 0.6612 ± 0.0033 | 0.5929 ± 0.0035 | 0.664 0.664 0.659 0.659 0.666 |
| Numerical → random sparse perturbation | 0.6506 ± 0.0080 | 0.6484 ± 0.0084 | 0.6208 ± 0.0100 | 0.646 0.661 0.651 0.655 0.640 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.6266 ± 0.0074 | 0.6266 ± 0.0074 | 1.3332 ± 0.1037 | 0.625 0.634 0.614 0.629 0.629 |
| Random sparse perturbation only (from θ0) | 0.5065 ± 0.0137 | 0.4251 ± 0.0754 | 0.7023 ± 0.0086 | 0.490 0.511 0.503 0.527 0.501 |
| θ0 (untrained) | 0.4993 ± 0.0018 | 0.3340 ± 0.0015 | 0.6987 ± 0.0058 | 0.499 0.496 0.501 0.501 0.499 |

### Accuracy / macro-F1 / cross-entropy on **dev** (mean ± SD over 5 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.6679 ± 0.0043 | 0.6659 ± 0.0042 | 0.5930 ± 0.0012 | 0.665 0.667 0.675 0.665 0.666 |
| LLM only  T_K(θ0) | 0.6326 ± 0.0199 | 0.6283 ± 0.0179 | 0.6261 ± 0.0192 | 0.625 0.654 0.602 0.642 0.640 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.6679 ± 0.0065 | 0.6649 ± 0.0066 | 0.5983 ± 0.0148 | 0.666 0.673 0.675 0.665 0.659 |
| LLM → numerical  N_G(T_K(θ0)) | 0.6766 ± 0.0033 | 0.6741 ± 0.0038 | 0.5882 ± 0.0047 | 0.678 0.680 0.674 0.672 0.679 |
| Numerical → random sparse perturbation | 0.6633 ± 0.0184 | 0.6607 ± 0.0193 | 0.6066 ± 0.0056 | 0.669 0.686 0.670 0.656 0.636 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.6518 ± 0.0078 | 0.6512 ± 0.0078 | 1.5005 ± 0.1118 | 0.649 0.647 0.664 0.655 0.644 |
| Random sparse perturbation only (from θ0) | 0.5089 ± 0.0209 | 0.4265 ± 0.0798 | 0.6974 ± 0.0064 | 0.528 0.526 0.477 0.513 0.501 |
| θ0 (untrained) | 0.5018 ± 0.0100 | 0.3354 ± 0.0061 | 0.6979 ± 0.0040 | 0.509 0.509 0.491 0.491 0.509 |

### Accuracy / macro-F1 / cross-entropy on **feedback** (mean ± SD over 5 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.7156 ± 0.0089 | 0.7111 ± 0.0093 | 0.5427 ± 0.0057 | 0.711 0.727 0.719 0.719 0.703 |
| LLM only  T_K(θ0) | 0.7094 ± 0.0388 | 0.7031 ± 0.0420 | 0.5280 ± 0.0140 | 0.734 0.680 0.742 0.734 0.656 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.7750 ± 0.0338 | 0.7708 ± 0.0347 | 0.5004 ± 0.0137 | 0.750 0.820 0.789 0.781 0.734 |
| LLM → numerical  N_G(T_K(θ0)) | 0.7562 ± 0.0128 | 0.7536 ± 0.0132 | 0.4918 ± 0.0066 | 0.758 0.758 0.766 0.734 0.766 |
| Numerical → random sparse perturbation | 0.7375 ± 0.0225 | 0.7335 ± 0.0256 | 0.5309 ± 0.0119 | 0.727 0.758 0.766 0.719 0.719 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.9141 ± 0.0055 | 0.9140 ± 0.0055 | 0.2039 ± 0.0049 | 0.914 0.906 0.914 0.922 0.914 |
| Random sparse perturbation only (from θ0) | 0.5250 ± 0.0230 | 0.4331 ± 0.0831 | 0.6853 ± 0.0075 | 0.547 0.523 0.492 0.547 0.516 |
| θ0 (untrained) | 0.5062 ± 0.0273 | 0.3388 ± 0.0164 | 0.6966 ± 0.0034 | 0.523 0.531 0.477 0.477 0.523 |

### Paired differences in accuracy on **test** (seed-level; exploratory)

| Difference | mean | 95% t-CI | sign-flip p | +/− seeds | per seed |
|---|---|---|---|---|---|
| Delta_s = A(num_then_llm) - A(llm_then_num) | -0.0103 | [-0.0137, -0.0070] | 0.062 | 0/5 | -0.013 -0.008 -0.008 -0.014 -0.009 |
| num_then_llm - num_only | -0.0002 | [-0.0068, +0.0064] | 1.000 | 3/1 | +0.000 +0.002 +0.002 -0.009 +0.004 |
| llm_then_num - num_only | +0.0101 | [+0.0056, +0.0146] | 0.062 | 5/0 | +0.013 +0.010 +0.009 +0.004 +0.014 |
| llm_only - num_only | -0.0261 | [-0.0424, -0.0099] | 0.062 | 0/5 | -0.032 -0.007 -0.035 -0.038 -0.019 |
| num_then_llm - num_then_perturb | +0.0014 | [-0.0114, +0.0142] | 0.875 | 2/2 | +0.005 -0.005 +0.000 -0.010 +0.017 |
| num_then_llm - num_continued_wallclock | +0.0255 | [+0.0159, +0.0351] | 0.062 | 5/0 | +0.026 +0.021 +0.037 +0.016 +0.027 |
| llm_then_num_x1 - num_only_x1 | +0.0101 | [+0.0056, +0.0146] | 0.062 | 5/0 | +0.013 +0.010 +0.009 +0.004 +0.014 |
| llm_then_num_x0.1 - num_only_x0.1 | +0.1214 | [+0.0497, +0.1930] | 0.062 | 5/0 | +0.139 +0.153 +0.144 +0.019 +0.153 |
| llm_then_num_x0.01 - num_only_x0.01 | +0.1296 | [+0.1129, +0.1463] | 0.062 | 5/0 | +0.124 +0.150 +0.125 +0.115 +0.134 |

### Paired differences in accuracy on **dev** (seed-level; exploratory)

| Difference | mean | 95% t-CI | sign-flip p | +/− seeds | per seed |
|---|---|---|---|---|---|
| Delta_s = A(num_then_llm) - A(llm_then_num) | -0.0087 | [-0.0181, +0.0007] | 0.125 | 1/4 | -0.011 -0.007 +0.001 -0.007 -0.019 |
| num_then_llm - num_only | -0.0000 | [-0.0056, +0.0056] | 1.000 | 2/1 | +0.001 +0.006 +0.000 +0.000 -0.007 |
| llm_then_num - num_only | +0.0087 | [+0.0012, +0.0162] | 0.125 | 4/1 | +0.013 +0.013 -0.001 +0.007 +0.013 |
| llm_only - num_only | -0.0353 | [-0.0642, -0.0064] | 0.062 | 0/5 | -0.040 -0.014 -0.073 -0.023 -0.026 |
| num_then_llm - num_then_perturb | +0.0046 | [-0.0119, +0.0210] | 0.562 | 3/2 | -0.002 -0.013 +0.006 +0.009 +0.023 |
| num_then_llm - num_continued_wallclock | +0.0161 | [+0.0081, +0.0240] | 0.062 | 5/0 | +0.017 +0.026 +0.011 +0.010 +0.015 |
| llm_then_num_x1 - num_only_x1 | +0.0087 | [+0.0012, +0.0162] | 0.125 | 4/1 | +0.013 +0.013 -0.001 +0.007 +0.013 |
| llm_then_num_x0.1 - num_only_x0.1 | +0.1211 | [+0.0583, +0.1839] | 0.062 | 5/0 | +0.144 +0.147 +0.136 +0.031 +0.147 |
| llm_then_num_x0.01 - num_only_x0.01 | +0.1390 | [+0.1244, +0.1536] | 0.062 | 5/0 | +0.124 +0.149 +0.133 +0.153 +0.136 |

### Corrected vs. newly introduced errors (summed over seeds)

| Transition | split | corrected | introduced | net | per seed (corrected/introduced) |
|---|---|---|---|---|---|
| num_only->num_then_llm | test | 227 | 229 | -2 | 37/37 48/44 52/49 38/55 52/44 |
| num_only->num_then_perturb | test | 497 | 512 | -15 | 82/91 126/113 155/152 51/50 83/106 |
| num_only->num_continued_wallclock | test | 1103 | 1337 | -234 | 222/269 218/253 216/280 223/269 224/266 |
| theta0->llm_only | test | 2858 | 1703 | +1155 | 532/313 443/169 649/441 699/489 535/291 |
| num_only->num_then_llm | feedback | 44 | 6 | +38 | 5/0 14/2 11/2 9/1 5/1 |
| num_only->num_then_perturb | feedback | 38 | 24 | +14 | 5/3 12/8 14/8 3/3 4/2 |
| num_only->num_continued_wallclock | feedback | 161 | 34 | +127 | 32/6 29/6 32/7 33/7 35/8 |
| theta0->llm_only | feedback | 222 | 92 | +130 | 47/20 29/10 54/20 58/25 34/17 |

### Compatibility: AdamW continuation of T_K(θ0) at m × lr (test)

| m | acc: LLM-start | acc: random-start | retention of LLM-correct examples | random-start acc on those examples | agreement with T_K(θ0) | rel. param change |
|---|---|---|---|---|---|---|
| 1 | 0.6624 ± 0.0032 | 0.6523 ± 0.0019 | 0.854 | 0.809 | 0.780 | 0.331 |
| 0.1 | 0.6415 ± 0.0150 | 0.5202 ± 0.0436 | 0.946 | 0.544 | 0.917 | 0.031 |
| 0.01 | 0.6292 ± 0.0124 | 0.4996 ± 0.0012 | 0.980 | 0.498 | 0.973 | 0.003 |

### Cost accounting (per seed, mean)

| Item | LLM-only trajectory | Num→LLM trajectory |
|---|---|---|
| rounds | 10.00 | 10.00 |
| accepted | 9.20 | 9.60 |
| rejected | 0.40 | 0.40 |
| invalid | 0.40 | 0.00 |
| params_changed_accepted | 605.00 | 1,477.00 |
| editor_input_tokens | 240,134.00 | 239,072.40 |
| editor_output_tokens | 18,791.40 | 18,816.80 |
| editor_thinking_tokens | 10,644.40 | 11,567.40 |
| editor_cost_usd | 2.30 | 2.29 |
| editor_wall_s | 180.88 | 180.86 |
| target_forward_examples | 2,560.00 | 2,560.00 |
| backward_steps | 0.00 | 0.00 |

Numerical phase N_G: 1000 backward steps, 64,000 forward examples, 0.073s wall per 1k steps on CPU. Continued-AdamW control ran 50,000 steps (cap binding in 5/5 seeds; wall-clock budget 181s). Perturbation control accepted 2.6/10 candidates on average.
Total editor cost for the phase: $22.93.