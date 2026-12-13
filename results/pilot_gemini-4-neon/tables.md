
### Accuracy / macro-F1 / cross-entropy on **dev** (mean ± SD over 3 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.6716 ± 0.0024 | 0.6689 ± 0.0026 | 0.5914 ± 0.0010 | 0.671 0.674 0.670 |
| LLM only  T_K(θ0) | 0.6728 ± 0.0053 | 0.6675 ± 0.0067 | 0.5911 ± 0.0043 | 0.670 0.679 0.670 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.6720 ± 0.0046 | 0.6674 ± 0.0054 | 0.5835 ± 0.0010 | 0.667 0.677 0.672 |
| LLM → numerical  N_G(T_K(θ0)) | 0.6934 ± 0.0161 | 0.6931 ± 0.0164 | 0.5770 ± 0.0061 | 0.675 0.698 0.706 |
| Numerical → random sparse perturbation | 0.6716 ± 0.0024 | 0.6689 ± 0.0026 | 0.5914 ± 0.0010 | 0.671 0.674 0.670 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.6533 ± 0.0173 | 0.6532 ± 0.0173 | 1.4584 ± 0.1296 | 0.655 0.670 0.635 |
| Random sparse perturbation only (from θ0) | 0.4885 ± 0.0040 | 0.3295 ± 0.0004 | 0.7010 ± 0.0035 | 0.484 0.491 0.491 |
| θ0 (untrained) | 0.4908 ± 0.0000 | 0.3292 ± 0.0000 | 0.7005 ± 0.0047 | 0.491 0.491 0.491 |
| LLM only (matched K=2) | 0.6697 ± 0.0080 | 0.6637 ± 0.0099 | 0.5915 ± 0.0023 | 0.666 0.679 0.664 |
| LLM → numerical (matched K=2) | 0.6896 ± 0.0107 | 0.6886 ± 0.0107 | 0.5750 ± 0.0056 | 0.678 0.698 0.693 |

### Accuracy / macro-F1 / cross-entropy on **feedback** (mean ± SD over 3 seeds)

| Condition | Accuracy | Macro-F1 | Cross-entropy | per-seed accuracy |
|---|---|---|---|---|
| Numerical only  N_G(θ0) | 0.7266 ± 0.0078 | 0.7227 ± 0.0084 | 0.5378 ± 0.0035 | 0.727 0.719 0.734 |
| LLM only  T_K(θ0) | 0.6823 ± 0.0369 | 0.6758 ± 0.0351 | 0.5544 ± 0.0126 | 0.711 0.695 0.641 |
| Numerical → LLM  T_K(N_G(θ0)) | 0.7552 ± 0.0119 | 0.7502 ± 0.0107 | 0.4997 ± 0.0152 | 0.766 0.758 0.742 |
| LLM → numerical  N_G(T_K(θ0)) | 0.7578 ± 0.0156 | 0.7562 ± 0.0180 | 0.5177 ± 0.0059 | 0.742 0.758 0.773 |
| Numerical → random sparse perturbation | 0.7266 ± 0.0078 | 0.7227 ± 0.0084 | 0.5378 ± 0.0035 | 0.727 0.719 0.734 |
| Numerical → continued AdamW (wall-clock matched, ≤50k steps) | 0.9010 ± 0.0119 | 0.9010 ± 0.0119 | 0.2125 ± 0.0063 | 0.914 0.898 0.891 |
| Random sparse perturbation only (from θ0) | 0.4766 ± 0.0000 | 0.3228 ± 0.0000 | 0.7023 ± 0.0046 | 0.477 0.477 0.477 |
| θ0 (untrained) | 0.4766 ± 0.0000 | 0.3228 ± 0.0000 | 0.7031 ± 0.0054 | 0.477 0.477 0.477 |
| LLM only (matched K=2) | 0.6823 ± 0.0226 | 0.6758 ± 0.0205 | 0.5679 ± 0.0173 | 0.695 0.695 0.656 |
| LLM → numerical (matched K=2) | 0.7448 ± 0.0119 | 0.7421 ± 0.0141 | 0.5276 ± 0.0035 | 0.734 0.758 0.742 |

### Paired differences in accuracy on **dev** (seed-level; exploratory)

| Difference | mean | 95% t-CI | sign-flip p | +/− seeds | per seed |
|---|---|---|---|---|---|
| Delta_s = A(num_then_llm) - A(llm_then_num) | -0.0176 | [-0.0333, -0.0019] | 0.250 | 0/3 | -0.010 -0.022 -0.021 |
| num_then_llm - num_only | +0.0004 | [-0.0078, +0.0086] | 1.000 | 2/1 | -0.003 +0.002 +0.002 |
| llm_then_num - num_only | +0.0218 | [-0.0184, +0.0620] | 0.250 | 3/0 | +0.005 +0.024 +0.037 |
| llm_only - num_only | +0.0011 | [-0.0064, +0.0087] | 1.000 | 1/1 | -0.001 +0.005 +0.000 |
| num_then_llm - num_then_perturb | +0.0004 | [-0.0078, +0.0086] | 1.000 | 2/1 | -0.003 +0.002 +0.002 |
| num_then_llm - num_continued_wallclock | +0.0187 | [-0.0206, +0.0580] | 0.250 | 3/0 | +0.013 +0.007 +0.037 |
| llm_then_num_x1 - num_only_x1 | +0.0218 | [-0.0184, +0.0620] | 0.250 | 3/0 | +0.005 +0.024 +0.037 |
| llm_then_num_x0.1 - num_only_x0.1 | +0.1881 | [+0.1733, +0.2029] | 0.250 | 3/0 | +0.181 +0.192 +0.192 |
| llm_then_num_x0.01 - num_only_x0.01 | +0.1892 | [+0.1778, +0.2006] | 0.250 | 3/0 | +0.185 +0.189 +0.194 |

### Corrected vs. newly introduced errors (summed over seeds)

| Transition | split | corrected | introduced | net | per seed (corrected/introduced) |
|---|---|---|---|---|---|
| num_only->num_then_llm | dev | 71 | 70 | +1 | 30/33 24/22 17/15 |
| num_only->num_then_perturb | dev | 0 | 0 | +0 | 0/0 0/0 0/0 |
| num_only->num_continued_wallclock | dev | 278 | 326 | -48 | 93/107 96/100 89/119 |
| theta0->llm_only | dev | 813 | 337 | +476 | 226/70 344/180 243/87 |
| num_only->num_then_llm | feedback | 18 | 7 | +11 | 7/2 6/1 5/4 |
| num_only->num_then_perturb | feedback | 0 | 0 | +0 | 0/0 0/0 0/0 |
| num_only->num_continued_wallclock | feedback | 89 | 22 | +67 | 32/8 30/7 27/7 |
| theta0->llm_only | feedback | 133 | 54 | +79 | 39/9 58/30 36/15 |

### Compatibility: AdamW continuation of T_K(θ0) at m × lr (dev)

| m | acc: LLM-start | acc: random-start | retention of LLM-correct examples | random-start acc on those examples | agreement with T_K(θ0) | rel. param change |
|---|---|---|---|---|---|---|
| 1 | 0.6934 ± 0.0161 | 0.6716 ± 0.0024 | 0.893 | 0.787 | 0.836 | 0.108 |
| 0.1 | 0.6797 ± 0.0046 | 0.4916 ± 0.0013 | 0.910 | 0.540 | 0.872 | 0.012 |
| 0.01 | 0.6800 ± 0.0046 | 0.4908 ± 0.0000 | 0.911 | 0.539 | 0.873 | 0.001 |

### Cost accounting (per seed, mean)

| Item | LLM-only trajectory | Num→LLM trajectory |
|---|---|---|
| rounds | 3.00 | 2.00 |
| accepted | 2.67 | 1.67 |
| rejected | 0.33 | 0.33 |
| invalid | 0.00 | 0.00 |
| params_changed_accepted | 4,457.33 | 994.00 |
| editor_input_tokens | 86,310.67 | 57,358.33 |
| editor_output_tokens | 44,008.00 | 32,717.33 |
| editor_thinking_tokens | 37,633.00 | 29,723.67 |
| editor_cost_usd | 0.92 | 0.66 |
| editor_wall_s | 274.39 | 202.47 |
| target_forward_examples | 768.00 | 512.00 |
| backward_steps | 0.00 | 0.00 |

Numerical phase N_G: 1000 backward steps, 64,000 forward examples, 0.075s wall per 1k steps on CPU. Continued-AdamW control ran 50,000 steps (cap binding in 3/3 seeds; wall-clock budget 202s). Perturbation control accepted 0.0/2 candidates on average.
Total editor cost for the phase: $4.75.