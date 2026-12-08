
### Accuracy / macro-F1 / cross-entropy on **dev** (mean ± SD over 3 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.6716 ± 0.0024 | 0.6689 ± 0.0026 | 0.5914 ± 0.0010 | 0.671 0.674 0.670 |
| LLM only  T_K(θ0) | 0.6334 ± 0.0095 | 0.6191 ± 0.0101 | 0.6635 ± 0.0544 | 0.641 0.623 0.636 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.6728 ± 0.0057 | 0.6690 ± 0.0046 | 0.5883 ± 0.0023 | 0.677 0.675 0.666 |
| LLM → numerical  N_G(T_K(θ0)) | 0.6732 ± 0.0143 | 0.6714 ± 0.0156 | 0.6007 ± 0.0212 | 0.662 0.669 0.689 |
| Numerical → random sparse perturbation | 0.6678 ± 0.0043 | 0.6650 ± 0.0043 | 0.5923 ± 0.0018 | 0.671 0.663 0.670 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.6533 ± 0.0173 | 0.6532 ± 0.0173 | 1.4584 ± 0.1296 | 0.655 0.670 0.635 |
| Random sparse perturbation only (from θ0) | 0.4878 ± 0.0043 | 0.3324 ± 0.0037 | 0.7010 ± 0.0034 | 0.483 0.490 0.491 |
| θ0 (untrained) | 0.4908 ± 0.0000 | 0.3292 ± 0.0000 | 0.7005 ± 0.0047 | 0.491 0.491 0.491 |

### Accuracy / macro-F1 / cross-entropy on **feedback** (mean ± SD over 3 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.7266 ± 0.0078 | 0.7227 ± 0.0084 | 0.5378 ± 0.0035 | 0.727 0.719 0.734 |
| LLM only  T_K(θ0) | 0.6823 ± 0.0163 | 0.6637 ± 0.0279 | 0.5172 ± 0.0230 | 0.688 0.695 0.664 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.7865 ± 0.0316 | 0.7831 ± 0.0320 | 0.5077 ± 0.0065 | 0.820 0.758 0.781 |
| LLM → numerical  N_G(T_K(θ0)) | 0.7786 ± 0.0296 | 0.7762 ± 0.0317 | 0.4859 ± 0.0059 | 0.766 0.758 0.812 |
| Numerical → random sparse perturbation | 0.7318 ± 0.0045 | 0.7276 ± 0.0044 | 0.5367 ± 0.0053 | 0.727 0.734 0.734 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.9010 ± 0.0119 | 0.9010 ± 0.0119 | 0.2125 ± 0.0063 | 0.914 0.898 0.891 |
| Random sparse perturbation only (from θ0) | 0.4792 ± 0.0045 | 0.3322 ± 0.0164 | 0.7016 ± 0.0053 | 0.477 0.484 0.477 |
| θ0 (untrained) | 0.4766 ± 0.0000 | 0.3228 ± 0.0000 | 0.7031 ± 0.0054 | 0.477 0.477 0.477 |

### Paired differences in accuracy on **dev** (seed-level; exploratory)

| Difference | mean | 95% t-CI | sign-flip p | +/− seeds | per seed |
|---|---|---|---|---|---|
| Delta_s = A(num_then_llm) - A(llm_then_num) | -0.0004 | [-0.0499, +0.0492] | 1.000 | 2/1 | +0.015 +0.007 -0.023 |
| num_then_llm - num_only | +0.0011 | [-0.0102, +0.0125] | 0.750 | 2/1 | +0.006 +0.001 -0.003 |
| llm_then_num - num_only | +0.0015 | [-0.0374, +0.0404] | 1.000 | 1/2 | -0.009 -0.006 +0.019 |
| llm_only - num_only | -0.0382 | [-0.0673, -0.0091] | 0.250 | 0/3 | -0.030 -0.052 -0.033 |
| num_then_llm - num_then_perturb | +0.0050 | [-0.0150, +0.0250] | 0.500 | 2/1 | +0.006 +0.013 -0.003 |
| num_then_llm - num_continued_wallclock | +0.0195 | [-0.0122, +0.0512] | 0.250 | 3/0 | +0.022 +0.006 +0.031 |
| llm_then_num_x1 - num_only_x1 | +0.0015 | [-0.0374, +0.0404] | 1.000 | 1/2 | -0.009 -0.006 +0.019 |
| llm_then_num_x0.1 - num_only_x0.1 | +0.1483 | [+0.1181, +0.1785] | 0.250 | 3/0 | +0.159 +0.135 +0.150 |
| llm_then_num_x0.01 - num_only_x0.01 | +0.1426 | [+0.1189, +0.1663] | 0.250 | 3/0 | +0.150 +0.132 +0.146 |

### Corrected vs. newly introduced errors (summed over seeds)

| Transition | split | corrected | introduced | net | per seed (corrected/introduced) |
|---|---|---|---|---|---|
| num_only->num_then_llm | dev | 43 | 40 | +3 | 22/17 15/14 6/9 |
| num_only->num_then_perturb | dev | 14 | 24 | -10 | 0/0 14/24 0/0 |
| num_only->num_continued_wallclock | dev | 278 | 326 | -48 | 93/107 96/100 89/119 |
| theta0->llm_only | dev | 923 | 550 | +373 | 355/224 193/78 375/248 |
| num_only->num_then_llm | feedback | 25 | 2 | +23 | 12/0 6/1 7/1 |
| num_only->num_then_perturb | feedback | 4 | 2 | +2 | 0/0 4/2 0/0 |
| num_only->num_continued_wallclock | feedback | 89 | 22 | +67 | 32/8 30/7 27/7 |
| theta0->llm_only | feedback | 155 | 76 | +79 | 59/32 35/7 61/37 |

### Compatibility: AdamW continuation of T_K(θ0) at m × lr (dev)

| m | acc: LLM-start | acc: random-start | retention of LLM-correct examples | random-start acc on those examples | agreement with T_K(θ0) | rel. param change |
|---|---|---|---|---|---|---|
| 1 | 0.6732 ± 0.0143 | 0.6716 ± 0.0024 | 0.823 | 0.802 | 0.736 | 0.334 |
| 0.1 | 0.6399 ± 0.0132 | 0.4916 ± 0.0013 | 0.983 | 0.446 | 0.972 | 0.029 |
| 0.01 | 0.6334 ± 0.0095 | 0.4908 ± 0.0000 | 0.999 | 0.445 | 0.999 | 0.003 |

### Cost accounting (per seed, mean)

| Item | LLM-only trajectory | Num→LLM trajectory |
|---|---|---|
| rounds | 5.00 | 5.00 |
| accepted | 5.00 | 4.67 |
| rejected | 0.00 | 0.33 |
| invalid | 0.00 | 0.00 |
| params_changed_accepted | 548.33 | 429.00 |
| editor_input_tokens | 118,694.00 | 118,207.33 |
| editor_output_tokens | 9,901.67 | 12,564.67 |
| editor_thinking_tokens | 5,745.00 | 8,963.33 |
| editor_cost_usd | 1.15 | 1.20 |
| editor_wall_s | 95.17 | 118.06 |
| target_forward_examples | 1,280.00 | 1,280.00 |
| backward_steps | 0.00 | 0.00 |

Numerical phase N_G: 1000 backward steps, 64,000 forward examples, 0.076s-ish wall per 1k steps on CPU. Continued-AdamW control ran 50,000 steps (cap binding in 3/3 seeds; wall-clock budget 118s). Perturbation control accepted 0.3/5 candidates on average.
Total editor cost for the phase: $7.03.