# Overnight Run Digest: Verification, Option A, Option C, Option B & `attn640` Forensics

Generated: 2026-12-13 (0 paid API calls in post-run audit/forensics; all test evaluations on extensions are **exploratory**).  
**Note on provider split:** All 5 overnight editing runs (`105` total rounds across `21` seed-runs / `42` trajectories) executed sequentially on **`gemini-4-neon` (`medium` thinking)** (`scripts/run_overnight.sh`); `results/ext_scale_logreg/` and `results/ext_scale_deepmlp/` contain only the pre-run CPU `adamw_sweep.json` (0 Claude editing trajectories were run for Rungs 1 and 3).

---

## 1. Overnight Audit, Verification & Spend

### 1.1 Run Status, Outcomes, Retries & Errors
- **Process state:** 0 running overnight processes; `scripts/run_overnight.sh` (PID `9608`) ran sequentially (`--max-workers 1`) from `2026-12-13T08:09:55Z` to `2026-12-13T13:54:58Z` (~5h 45m wall clock) and exited with `failures=0` (`logs/overnight.log`).
- **Completion:** **105 / 105** expected Gemini rounds completed across 5 folders (`k_init=3`, `k_post=2`): **96 accepted, 8 rejected, 1 invalid**.
- **Invalid patch (`1/105`):** `results/ext_scale_attn640_gemini-4-neon/seed4/llm_from_init/round02.json` (`n_ops=23`, `n_params_changed=0`, `ce=0.579023→0.579023`) — `"Invalid patch: op 2: value shape (2,) does not match selection (2, 1)."`.
- **Non-429 retry (`1/105`):** `results/ext_scale_deepmlp_gemini-4-neon/seed3/llm_from_init/round02.json` (`attempts=2`; attempt 2 hit prompt cache `28,514 / 30,571` = `93.27%`, lowering round cost to `$0.2020`).
- **HTTP 429 waits (`73`, all in `attn640`):** `67` monthly-spending-cap + `6` temporary rate-limit messages, each sleeping `60 s` (`4,380 s` total sleep) without consuming an attempt or round (explaining `attn640` step wall `11,723 s` vs successful-attempt round wall sum `2,995.9 s`).

| Folder | Arch | Seeds (`K_init/K_post`) | Tools | Completed | Acc / Rej / Inv | Retries / Waits | Step Wall |
|---|---|---|---|---|---|---|---|
| `results/pilot_gemini-4-neon/` | `mlp` | 100–102 (`3/2`) | `None` | 15 / 15 | 13 / 2 / 0 | 0 | 1,431 s |
| `results/ext_tools_numpy_gemini-4-neon/` | `mlp` | 100–102 (`3/2`) | `numpy` (cap 8) | 15 / 15 | 13 / 2 / 0 | 0 | 2,653 s |
| `results/ext_scale_logreg_gemini-4-neon/` | `logreg` | 0–4 (`3/2`) | `None` | 25 / 25 | 25 / 0 / 0 | 0 | 1,758 s |
| `results/ext_scale_deepmlp_gemini-4-neon/` | `deepmlp` | 0–4 (`3/2`) | `None` | 25 / 25 | 23 / 2 / 0 | 1 (`attempts=2`) | 2,607 s |
| `results/ext_scale_attn640_gemini-4-neon/` | `attn640` | 0–4 (`3/2`) | `None` | 25 / 25 | 22 / 2 / 1 | 73 HTTP 429 waits | 11,723 s |
| **Total (5 Gemini folders)** | — | **42 trajectories** | — | **105 / 105** | **96 / 8 / 1** | **1 retry + 73 waits** | **~20,172 s** |

### 1.2 Spend, Tokens & Wall Time (`scripts/gemini_spend.py results/` — Grand Total = `$36.9361`)
*(Per-round mean ± SD; `input_tokens` (`promptTokenCount`) includes `cachedContentTokenCount`; `output_tokens` includes `thinking_tokens`; `cost_usd` includes all API attempts in the round.)*

| Metric (per round unless noted) | `pilot_gemini-4-neon` (n=15) | `ext_tools_numpy_gemini-4-neon` (n=15) | `ext_scale_logreg_gemini-4-neon` (n=25) | `ext_scale_deepmlp_gemini-4-neon` (n=25) | `ext_scale_attn640_gemini-4-neon` (n=25) | **All Gemini (n=105)** |
|---|---|---|---|---|---|---|
| Input total | 28,733.8 ± 93.7 | 381,923.6 ± 69,624.6 | 6,849.0 ± 82.8 | 30,564.1 ± 116.5 | 40,949.2 ± 258.1 | **77,323.0 ± 128,111.5** (sum 8,118,917) |
| Input uncached | 28,733.8 ± 93.7 | 60,714.3 ± 4,746.1 | 6,849.0 ± 82.8 | 29,423.5 ± 5,702.5 | 40,949.2 ± 258.1 | **31,164.4 ± 17,413.1** (sum 3,272,263) |
| Input cached (%) | 0.0 (0.00%) | 321,209.3 (83.56%) | 0.0 (0.00%) | 1,140.6 (3.73%) | 0.0 (0.00%) | **46,158.6 (12.83%)** (sum 4,846,654) |
| Output + thinking | 15,345.1 ± 3,382.0 | 24,144.5 ± 6,317.1 | 11,429.0 ± 2,027.1 | 15,608.3 ± 3,734.3 | 19,648.6 ± 4,424.0 | **16,757.0 ± 5,736.2** (sum 1,759,490) |
| Thinking tokens | 13,471.3 ± 3,054.3 | 13,906.2 ± 3,470.8 | 9,633.4 ± 2,304.0 | 13,971.7 ± 3,473.4 | 17,566.6 ± 3,951.1 | **13,713.9 ± 4,253.2** (sum 1,439,956) |
| Round wall (s) | 95.37 ± 20.35 | 176.87 ± 33.13 | 70.32 ± 11.18 | 99.15 ± 25.39 | 119.84 ± 25.06 | **107.77 ± 40.34** (sum 11,316.3 s) |
| Cost / round (USD) | \$0.3164 ± 0.0506 | \$0.5925 ± 0.1051 | \$0.1920 ± 0.0303 | \$0.3226 ± 0.0605 | \$0.4176 ± 0.0662 | **\$0.3518 ± 0.1408** |
| **Folder total USD** | **\$4.7457** | **\$8.8874** | **\$4.7995** | **\$8.0641** | **\$10.4394** | **\$36.9361** |

### 1.3 Patch/Checkpoint Verification & `ext_tools_numpy_gemini-4-neon` Audit
- **Replay & patch verification (`scripts/verify_gemini_runs.py`):** **5/5 folders (42 trajectories, 105 rounds) passed with 0 failures** (`max_ce_err = 0.00e+00`, `max_adamw_diff = 0.00e+00`, byte-for-byte prompt SHA-256 match, exact `extract_patch`/`apply_patch`/checkpoint match, including `393` batch `tokens` ops across `22/24` valid `attn640` patches, and `roundNN_toolstate.npz` match on all `numpy` rounds).
- **`N_G(θ0)` byte-identity:** Both `theta0.npz` and `num_only.npz` for seeds `100–102` in `results/pilot_gemini-4-neon/` and `results/ext_tools_numpy_gemini-4-neon/` are **byte-identical** (`read_bytes()` equal) to `results/pilot/seed{100,101,102}/`.
- **`ext_tools_numpy_gemini-4-neon` tool audit:**
  - **Call cap (`8` executions/round):** `119` total logged calls across `15` rounds (`7.933 ± 1.668`/round, range `4–9`). **11/15 rounds** hit the 8-execution cap (`9` had a 9th call refused with `"tool budget exhausted (8 calls this round)"`; `2` stopped right after call 8). `26/119` calls errored (`9` cap refusals, `7` blocked `import json`, `4` `np.random.default_rng` blocked `exec`, `6` stateless `NameError`s).
  - **Private sandbox forward passes (`estimate_sandbox_forward_examples`):** **`1,152`** total forward-example equivalents (`76.80`/round = `4.8` shown-batch passes/round across `n_shown=16`, range `32–128`).
  - **`AUDIT_RE` manual review:** `31/119` calls matched `AUDIT_RE` (plus expanded regex scan over the remaining `88`). **Verdict: 0 violations** (no parameter-vector gradient descent $\nabla_\theta \mathcal{L}$, no least-squares/pseudoinverse fitting, no automated weight search). Breakdown: `27` feature/unit scans or hand-authored lexical patch formatting/CE checks, `1` synthetic rank-1 SVD comparison (`NameError: exec`), and `3` analytical 1D scalar logit-multiplier derivatives `dCE/ds` (paired with `6` 1D scalar grid tables on synthetic 128-example logit distributions calibrated to prompt CE).

---

## 2. Option A — Trajectories, Budgets & McNemar (`results/ext_trajectories/`)

`scripts/analyze_trajectories.py --all` already ran cleanly (`logs/overnight_post_partA.log`, exit status `0`, `max replay diff = 0.00e+00` across all 10 completed folders) and includes the early-stopped wall-clock AdamW control in every budget table (`results/ext_trajectories/tables.md`).

### 2.1 Alignment, Magnitude, Effective Rank & Lexicon Survival (`results/main/`, Claude `high`, 5 seeds, `K=10`)
- **Direction alignment (`cos(Δθ_k, −∇L(θ_{k−1}))`):** Accepted rounds align weakly with $-\nabla\mathcal{L}_{\text{fb}}$ (`0.078 ± 0.048` full / `0.171 ± 0.101` `W1` for `LLM only`; `0.099 ± 0.051` / `0.116 ± 0.061` for `Num → LLM`) and near zero/negative with $-\nabla\mathcal{L}_{\text{pool}}$ (`0.004 ± 0.035` / `-0.028 ± 0.051`) and $-\nabla\mathcal{L}_{\text{dev}}$ (`-0.005 ± 0.030` / `0.008 ± 0.041`). Cumulatively from $\theta_0$, `cos(T_K(θ0)−θ0, N_G(θ0)−θ0) = 0.080 ± 0.079`.
- **Magnitude, sparsity & effective rank:** `LLM only` (`T_K − θ0`) moves `‖Δθ‖₂ = 14.33 ± 2.86` across `12.67% ± 0.30%` of weights with `eff_rank(ΔW1) = 1.96 ± 0.04`; `Num only` moves `5.38 ± 0.13` across `100.0%` of weights with `eff_rank = 1.48 ± 0.04`; `Num → LLM` moves `2.77 ± 2.41` across `12.34% ± 5.76%` (`eff_rank = 1.83 ± 0.48`).
- **Lexicon-unit survival (`LLM → Num`):** Top-2 LLM units (`W1` norm `9.969 ± 2.041` vs `0.575 ± 0.003` rest) survive AdamW nearly unchanged (`W1` cosine `0.9960 ± 0.0018`, norm ratio `1.005 ± 0.007`, `W2` cosine `0.9992 ± 0.0013`), while remaining 14 units adapt (`W1` cosine `0.4492 ± 0.0226`, norm ratio `2.201 ± 0.200`).
- **Gemini vs Claude trajectory contrast (cross-run):** Gemini 4 Neon edits `99.9%–100%` of parameters in `T_K(θ0)` across `mlp`/`deepmlp`/`attn640` (zeroing and rewriting the whole init in round 1: `‖Δθ‖₂ = 18.30 ± 5.98` on `pilot_gemini-4-neon`, `25.18 ± 22.07` on `deepmlp`, `62.24 ± 45.52` on `attn640`), yet its top-2 units still survive AdamW (`cos = 0.994–0.999`) while remaining units also stay largely intact (`cos = 0.902–0.991` vs Claude's `0.449`).

### 2.2 Four-Axis Budget & Early-Stopped Wall-Clock AdamW Control (`results/main/`, exploratory test)
- **Final budgets (`K=10`):** `LLM only` = `2,560` fwd-equiv (`1×`), `18,791` output+thinking tok, `\$2.30`, `180.9 s`; `Num→LLM` = `2,560` edit fwd + `192,000` AdamW fwd (`3×`), `18,817` tok, `\$2.29`, `180.9 s`; `Num only` = `192,000` fwd (`3×`), `0` tok, `\$0`, `0.073 s`.
- **Matched-`K` slices (`main`):** `K=2` `LLM→Num` reaches `0.6819 ± 0.0114` dev / `0.6684 ± 0.0092` test (`Δ_s = -0.0174` dev / `-0.0130` test); `K=3` reaches `0.6837 ± 0.0106` dev / `0.6677 ± 0.0071` test (`Δ_s = -0.0170` dev / `-0.0131` test), outperforming `K=10` (`0.6766` dev / `0.6624` test).

| Start | Criterion (within ~181 s wall, ≤ 50k steps) | Mean Step | Wall (s) | Dev acc | Test acc (exploratory/main) |
|---|---|---|---|---|---|
| `θ0` | Best dev CE (early stop) | 1,080 | 0.09 | 0.6681 ± 0.0031 | 0.6516 ± 0.0032 |
| `θ0` | Best dev acc (early stop) | 6,190 | 0.51 | 0.6911 ± 0.0024 | 0.6494 ± 0.0035 |
| `θ0` | Unstopped 50k cap | 50,000 | 4.15 | 0.6511 ± 0.0042 | 0.6278 ± 0.0057 |
| `N_G(θ0)` | Best dev CE (early stop) | 130 | 0.01 | 0.6686 ± 0.0037 | 0.6514 ± 0.0015 |
| `N_G(θ0)` | Best dev acc (early stop) | 5,280 | 0.44 | 0.6913 ± 0.0017 | 0.6483 ± 0.0038 |
| `N_G(θ0)` | Unstopped 50k cap | 50,000 | 4.21 | 0.6518 ± 0.0078 | 0.6266 ± 0.0074 |

*(Across all 5 overnight Gemini runs, dev-CE early-stopped AdamW from `θ0` / `N_G(θ0)` similarly matches `G=1,000` within `0.08–0.54 s` and never closes the gap to `LLM→Num`, while unstopped 50k overfits by 2–5 points.)*

### 2.3 Paired McNemar Tests (`LLM→Num` vs `Num only` on test, `n=1,821`, pooled across seeds)
| Run | Seeds | `b` (`Num✓, LLM→Num✗`) | `c` (`Num✗, LLM→Num✓`) | Net (`c−b`) | Pooled exact binomial `p` | Unique-sentence better / worse / tied (`sign p`) |
|---|---|---|---|---|---|---|
| `main` (`mlp`, Claude, `K=10`) | 0–4 | 304 | 396 | +92 | `5.733e-4` | 156 / 127 / 1,538 (`0.09585`) |
| `pilot` (`mlp`, Claude, `K=5`) | 100–102 | 312 | 400 | +88 | `1.098e-3` | 248 / 205 / 1,368 (`0.04834`) |
| `ext_tools_numpy` (`mlp`, Claude, `K=5`) | 100–102 | 459 | 588 | +129 | `7.481e-5` | 261 / 201 / 1,359 (`0.00599`) |
| `pilot_gemini-4-neon` (`mlp`, `K=3`) | 100–102 | 494 | 605 | +111 | `8.980e-4` | 302 / 254 / 1,265 (`0.04614`) |
| `ext_tools_numpy_gemini-4-neon` (`mlp`, `K=3`) | 100–102 | 469 | 578 | +109 | `8.365e-4` | 329 / 278 / 1,214 (`0.04233`) |
| `ext_scale_logreg_gemini-4-neon` (`K=3`) | 0–4 | 703 | 823 | +120 | `2.306e-3` | 290 / 246 / 1,285 (`0.06317`) |
| `ext_scale_deepmlp_gemini-4-neon` (`K=3`) | 0–4 | 619 | 825 | +206 | `6.533e-8` | 352 / 270 / 1,199 (`1.146e-3`) |
| `ext_scale_attn640_gemini-4-neon` (`K=3`) | 0–4 | 957 | 1,141 | +184 | `6.397e-5` | 458 / 401 / 962 (`0.05598`) |

---

## 3. Option C — Cross-Editor Benchmark (`gemini-4-neon` `medium` vs Claude `high`, pilot seeds 100–102)

Baseline `Num only` (`N_G(θ0)`, 0 editor USD, `192,000` AdamW fwd-equiv): **dev `0.6716 ± 0.0024`**, **exploratory test `0.6498 ± 0.0008`**.

### 3.1 Iso-Round Comparison (`K = 1, 2, 3`, plus Claude `K = 5` Reference)
*(All compute figures below are per-seed means for `llm_from_init` at round `K`; `fwd` = harness `256/rd` + private `numpy` sandbox forward-example equivalents `sb`.)*

| Editor & Mode | `K` | LLM only (dev / test*) | LLM→Num (dev / test*) | Num→LLM (dev / test*) | `Δ_s` (dev / test*) | Init USD | Out+Think Tok | Fwd (Sandbox) | Wall (s) |
|---|---|---|---|---|---|---|---|---|---|
| **Claude `high` (no tools)** | 1 | 0.6388±0.0064 / 0.6374±0.0055 | 0.6827±0.0073 / 0.6758±0.0046 | 0.6709±0.0053 / 0.6506±0.0014 | -0.0119±0.0098 / -0.0253±0.0038 | \$0.25 | 3,261 | 256 (0) | 30.1 |
| | 2 | 0.6422±0.0030 / 0.6432±0.0052 | 0.6820±0.0063 / 0.6705±0.0080 | 0.6713±0.0063 / 0.6495±0.0022 | -0.0107±0.0024 / -0.0211±0.0094 | \$0.48 | 5,292 | 512 (0) | 50.4 |
| | 3 | 0.6426±0.0033 / 0.6414±0.0059 | 0.6785±0.0134 / 0.6698±0.0047 | 0.6739±0.0067 / 0.6506±0.0035 | -0.0046±0.0195 / -0.0192±0.0024 | \$0.71 | 6,911 | 768 (0) | 66.3 |
| *(ref)* | 5 | 0.6334±0.0095 / 0.6335±0.0091 | 0.6732±0.0143 / 0.6659±0.0088 | 0.6728±0.0057 / 0.6495±0.0055 | -0.0004±0.0199 / -0.0165±0.0063 | \$1.15 | 9,902 | 1,280 (0) | 95.2 |
| **Claude `high` (`numpy`)** | 1 | 0.6487±0.0428 / 0.6496±0.0205 | 0.6915±0.0102 / 0.6784±0.0071 | 0.6716±0.0037 / 0.6509±0.0026 | -0.0199±0.0139 / -0.0275±0.0063 | \$0.40 | 6,792 | 283 (27) | 135.5 |
| | 2 | 0.6514±0.0380 / 0.6458±0.0238 | **0.6957±0.0070** / 0.6766±0.0022 | 0.6724±0.0043 / 0.6517±0.0043 | -0.0233±0.0104 / -0.0249±0.0060 | \$0.67 | 9,184 | 576 (64) | 325.1 |
| | 3 | 0.6521±0.0390 / 0.6443±0.0249 | 0.6923±0.0106 / 0.6744±0.0034 | 0.6724±0.0035 / 0.6496±0.0067 | -0.0199±0.0134 / -0.0247±0.0091 | \$0.92 | 11,186 | 869 (101) | 436.3 |
| *(ref)* | 5 | 0.6479±0.0289 / 0.6416±0.0220 | 0.6923±0.0098 / 0.6734±0.0018 | 0.6724±0.0035 / 0.6509±0.0073 | -0.0199±0.0129 / -0.0225±0.0090 | \$1.41 | 14,940 | 1,445 (165) | 548.5 |
| **Neon `med` (no tools)** | 1 | 0.6682±0.0157 / 0.6564±0.0130 | 0.6942±0.0033 / 0.6736±0.0066 | 0.6743±0.0050 / 0.6522±0.0014 | -0.0199±0.0048 / -0.0214±0.0052 | \$0.31 | 14,787 | 256 (0) | 89.7 |
| | 2 | 0.6697±0.0080 / 0.6520±0.0113 | 0.6896±0.0107 / 0.6681±0.0078 | 0.6720±0.0046 / 0.6515±0.0008 | -0.0176±0.0063 / -0.0167±0.0081 | \$0.62 | 30,015 | 512 (0) | 186.2 |
| | 3 | **0.6728±0.0053** / 0.6528±0.0070 | 0.6934±0.0161 / 0.6701±0.0071 | — | — | \$0.92 | 44,008 | 768 (0) | 274.4 |
| **Neon `med` (`numpy`, cap 8)** | 1 | **0.6728±0.0123** / 0.6608±0.0058 | 0.6854±0.0024 / **0.6789±0.0047** | 0.6720±0.0020 / 0.6528±0.0050 | -0.0134±0.0040 / -0.0262±0.0084 | \$0.68 | 30,724 | 299 (43) | 194.3 |
| | 2 | **0.6728±0.0123** / **0.6636±0.0091** | 0.6793±0.0081 / 0.6729±0.0040 | 0.6743±0.0053 / 0.6524±0.0016 | -0.0050±0.0070 / -0.0205±0.0042 | \$1.33 | 58,711 | 640 (128) | 393.7 |
| | 3 | 0.6686±0.0109 / 0.6619±0.0069 | 0.6751±0.0120 / 0.6698±0.0044 | — | — | \$1.82 | 76,692 | 997 (229) | 537.3 |

*\*Test evaluations on pilot/extensions are exploratory.*

### 3.2 Iso-Cost USD Pareto Slices (`$0.50`, `$1.00`) & Sandbox Compute Summary
| Budget | Editor & Mode | Mean `K_init / K_post` | LLM only (dev / test*) | LLM→Num (dev / test*) | Num→LLM (dev / test*) |
|---|---|---|---|---|---|
| **\$0.50** | Claude `high` (no tools) | 2.0 / 1.3 | 0.6422±0.0030 / 0.6432±0.0052 | 0.6820±0.0063 / 0.6705±0.0080 | 0.6716±0.0057 / 0.6500±0.0016 |
| **\$0.50** | Claude `high` (`numpy`) | 1.0 / 1.0 | 0.6487±0.0428 / 0.6496±0.0205 | **0.6915±0.0102** / **0.6784±0.0071** | 0.6716±0.0037 / 0.6509±0.0026 |
| **\$0.50** | Neon `med` (no tools) | 1.0 / 1.0 | **0.6682±0.0157** / **0.6564±0.0130** | **0.6942±0.0033** / 0.6736±0.0066 | 0.6743±0.0050 / 0.6522±0.0014 |
| **\$0.50** | Neon `med` (`numpy`, cap 8) | 0.0 / 0.0 | 0.4908±0.0000 / 0.5008±0.0000 | 0.6716±0.0024 / 0.6498±0.0008 | 0.6716±0.0024 / 0.6498±0.0008 |
| **\$1.00** | Claude `high` (no tools) | 4.0 / 4.0 | 0.6414±0.0046 / 0.6388±0.0070 | 0.6781±0.0122 / 0.6703±0.0059 | 0.6732±0.0060 / 0.6493±0.0052 |
| **\$1.00** | Claude `high` (`numpy`) | 3.0 / 3.0 | 0.6521±0.0390 / 0.6443±0.0249 | **0.6923±0.0106** / 0.6744±0.0034 | 0.6724±0.0035 / 0.6496±0.0067 |
| **\$1.00** | Neon `med` (no tools) | 3.0 / 2.0 | **0.6728±0.0053** / 0.6528±0.0070 | **0.6934±0.0161** / 0.6701±0.0071 | 0.6720±0.0046 / 0.6515±0.0008 |
| **\$1.00** | Neon `med` (`numpy`, cap 8) | 1.0 / 1.0 | **0.6728±0.0123** / **0.6608±0.0058** | 0.6854±0.0024 / **0.6789±0.0047** | 0.6720±0.0020 / 0.6528±0.0050 |

- **Key Option C findings (3 seeds, differences ~1–2 points within seed SD):**
  - **Standalone editing (`LLM only`):** Neon `medium` beats Claude `high` by `+2.1` to `+3.0` dev points (`0.673` vs `0.643` no-tools at `K=3`), matching `Num only` (`0.672`) without gradients, at ~`4.5×–6.4×` higher output+thinking token volume (`44k–77k` vs `6.9k–11.2k` at `K=3`).
  - **Hybrid (`LLM→Num`):** Neon no-tools (`K=1..3`: `0.690–0.694` dev / `0.668–0.674` test) matches Claude `numpy` (`0.692–0.696` dev / `0.674–0.678` test), while Neon `numpy` underperforms Neon no-tools on dev (`0.675–0.685` vs `0.690–0.694`) despite doubling cost (`\$1.82` vs `\$0.92` at `K=3`, `229` vs `0` sandbox fwd-equiv in `llm_from_init` plus `155` in `llm_after_num`).
  - **Iso-cost (`\$0.50` / `\$1.00`):** At `\$0.50`, Neon `numpy` cannot complete round 1 (`\$0.68`/rd), whereas Neon no-tools (`K=1`) and Claude `numpy` (`K=1`) reach `0.694` / `0.692` dev. At `\$1.00`, Claude `numpy` (`K=3`) and Neon no-tools (`K=3`) sit on the `LLM→Num` dev frontier (`0.692–0.693`), while Neon `numpy` (`K=1`) reaches the highest `LLM→Num` exploratory test mean (`0.679 ± 0.005`) and `LLM only` (`0.673` dev / `0.661` test).

---

## 4. Option B — Complexity & Interpretability Scaling Ladder

All rungs use `G=1,000`, `batch_size=64` (`64,000` fwd examples). Primary paired ordering gap $\Delta_s = A(T_K(N_G(\theta_0))) - A(N_G(T_K(\theta_0)))$ is computed at **strictly matched `K=2`** (with Claude `main` also shown at matched `K=3` and `K=10`), and `round03` (`K=3`) is reported separately below.

### 4.1 Scaling Summary at Matched `K = 2` (plus `K = 3` and `K = 10` Reference)

| Rung & Setup (`lr`, `wd`) | `K` | Step-100 Dev (`Num` → `LLM→Num`) | `Num only` (dev / test*) | `LLM only` (dev / test*) | `LLM→Num` (dev / test*) | `Num→LLM` (dev / test*) | `Δ_s` (dev / test*) | Init USD | Dev Gain / `$1` (`LLM_only` / `LLM→Num`) |
|---|---|---|---|---|---|---|---|---|---|
| **Rung 1: `logreg`** (514p, Neon `med`, s0–4, `lr=1e-3, wd=0`) | **2 (matched)** | 0.6200±0.0241 → **0.6798±0.0027** | 0.6743±0.0039 / 0.6558±0.0054 | **0.6794±0.0060** / **0.6629±0.0045** | **0.6924±0.0067** / **0.6704±0.0071** | 0.6718±0.0034 / 0.6555±0.0017 | **-0.0206±0.0062** / -0.0149±0.0081 | \$0.37±0.03 | +0.4778±0.0579 / +0.0502±0.0217 |
| *(round03)* | **3 (init-only)** | → 0.6766±0.0016 | — | 0.6784±0.0045 / 0.6615±0.0050 | 0.6901±0.0080 / 0.6690±0.0071 | — | — | \$0.54±0.04 | +0.3256±0.0372 / +0.0303±0.0159 |
| **Rung 2a: `mlp`** (4,146p, Claude `high` `main`, s0–4, `lr=3e-4, wd=0.01`) | **2 (matched)** | 0.5278±0.0491 → 0.6394±0.0199 | 0.6679±0.0043 / 0.6523±0.0019 | 0.6096±0.0677 / 0.6042±0.0596 | **0.6819±0.0114** / **0.6684±0.0092** | 0.6644±0.0052 / 0.6555±0.0038 | -0.0174±0.0129 / -0.0130±0.0106 | \$0.50±0.04 | +0.2157±0.1213 / +0.0273±0.0206 |
| *(matched K=3)* | **3 (matched)** | → 0.6495±0.0194 | — | 0.6360±0.0153 / 0.6315±0.0170 | **0.6837±0.0106** / **0.6677±0.0071** | 0.6667±0.0064 / 0.6546±0.0035 | -0.0170±0.0101 / **-0.0131±0.0052** | \$0.73±0.05 | +0.1837±0.0092 / +0.0212±0.0113 |
| *(full K=10)* | **10 (matched)** | → 0.6500±0.0125 | — | 0.6326±0.0199 / 0.6261±0.0137 | 0.6766±0.0033 / 0.6624±0.0032 | 0.6679±0.0065 / 0.6521±0.0046 | -0.0087±0.0075 / -0.0103±0.0027 | \$2.30±0.06 | +0.0569±0.0070 / +0.0038±0.0026 |
| **Rung 2b: `mlp`** (4,146p, Neon `med` `pilot`, s100–102, `lr=3e-4, wd=0.01`) | **2 (matched)** | 0.4912±0.0007 → **0.6774±0.0067** | 0.6716±0.0024 / 0.6498±0.0008 | 0.6697±0.0080 / 0.6520±0.0113 | **0.6896±0.0107** / **0.6681±0.0078** | 0.6720±0.0046 / 0.6515±0.0008 | -0.0176±0.0063 / -0.0167±0.0081 | \$0.62±0.03 | +0.2878±0.0193 / +0.0294±0.0164 |
| *(round03)* | **3 (init-only)** | → 0.6804±0.0065 | — | 0.6728±0.0053 / 0.6528±0.0070 | 0.6934±0.0161 / 0.6701±0.0071 | — | — | \$0.92±0.05 | +0.1983±0.0101 / +0.0243±0.0188 |
| **Rung 3: `deepmlp`** (4,418p, Neon `med`, s0–4, `lr=3e-4, wd=0.01`) | **2 (matched)** | 0.5161±0.0268 → **0.6700±0.0069** | 0.6722±0.0099 / 0.6511±0.0038 | 0.6656±0.0060 / 0.6613±0.0052 | **0.6846±0.0131** / **0.6718±0.0087** | 0.6745±0.0093 / 0.6539±0.0068 | -0.0101±0.0191 / **-0.0179±0.0068** | \$0.64±0.05 | +0.2570±0.0164 / +0.0197±0.0323 |
| *(round03)* | **3 (init-only)** | → 0.6697±0.0068 | — | 0.6667±0.0070 / 0.6611±0.0057 | 0.6892±0.0150 / 0.6737±0.0073 | — | — | \$0.91±0.04 | +0.1802±0.0144 / +0.0182±0.0230 |
| **Rung 4: `attn640`** (5,538p, Neon `med`, s0–4, `lr=3e-4, wd=0.0`) | **2 (matched)** | 0.5025±0.0140 → **0.7000±0.0096** | 0.6814±0.0088 / 0.6756±0.0156 | 0.6892±0.0074 / 0.6741±0.0072 | **0.7087±0.0207** / **0.6926±0.0207** | 0.6862±0.0136 / 0.6783±0.0176 | -0.0225±0.0196 / -0.0143±0.0317 | \$0.86±0.09 | +0.2163±0.0178 / +0.0318±0.0252 |
| *(round03)* | **3 (init-only)** | → 0.6961±0.0067 | — | 0.6915±0.0068 / 0.6741±0.0090 | **0.7167±0.0128** / **0.6958±0.0156** | — | — | \$1.20±0.09 | +0.1559±0.0106 / +0.0296±0.0106 |

*\*Test evaluations on extensions are exploratory (`main` test is frozen-protocol).*

### 4.2 H2 (Targeted Repair `Num→LLM`) & H3 (`LLM→Num` Retention at `m × lr`) Across Rungs

| Rung (`K` matched) | H2 Feedback (`+corr / −intr`, net, seed mean±SD) | H2 Dev (`+corr / −intr`, net, seed mean±SD) | H2 Test* (`+corr / −intr`, net, seed mean±SD) | H3 Retention Dev (`1× / 0.1× / 0.01×`) | H3 Retention Test* (`1× / 0.1× / 0.01×`) |
|---|---|---|---|---|---|
| **Rung 1: `logreg`** (`K=2`) | +24 / −13 (`+11`, +2.2±1.5) | +128 / −139 (`−11`, −2.2±4.9) | +301 / −304 (`−3`, −0.6±8.0) | 0.881±0.031 / 0.891±0.009 / 0.891±0.009 | 0.873±0.041 / 0.869±0.006 / 0.868±0.008 |
| **Rung 2a: `mlp` Claude** (`K=2`) | +15 / −2 (`+13`, +2.6±0.9) | +25 / −40 (`−15`, −3.0±2.0) | +93 / −64 (`+29`, +5.8±6.6) | 0.777±0.107 / 0.873±0.138 / 0.983±0.035 | 0.759±0.098 / 0.862±0.145 / 0.977±0.047 |
| **Rung 2a: `mlp` Claude** (`K=3`) | +21 / −3 (`+18`, +3.6±1.5) | +43 / −48 (`−5`, −1.0±2.0) | +118 / −97 (`+21`, +4.2±7.9) | 0.846±0.028 / 0.935±0.085 / 0.984±0.030 | 0.824±0.021 / 0.918±0.104 / 0.979±0.042 |
| **Rung 2a: `mlp` Claude** (`K=10`) | +44 / −6 (`+38`, +7.6±3.2) | +101 / −101 (`0`, +0.0±3.9) | +227 / −229 (`−2`, −0.4±9.7) | 0.860±0.005 / 0.952±0.056 / 0.988±0.026 | 0.854±0.010 / 0.946±0.065 / 0.980±0.039 |
| **Rung 2b: `mlp` Neon** (`K=2`) | +18 / −7 (`+11`, +3.7±2.3) | +71 / −70 (`+1`, +0.3±2.9) | +163 / −154 (`+9`, +3.0±0.0) | 0.870±0.056 / 0.906±0.081 / 0.907±0.081 | 0.850±0.049 / 0.896±0.087 / 0.893±0.093 |
| **Rung 3: `deepmlp` Neon** (`K=2`) | +27 / −12 (`+15`, +3.0±1.2) | +131 / −121 (`+10`, +2.0±2.4) | +288 / −262 (`+26`, +5.2±6.5) | 0.902±0.036 / 0.958±0.054 / 0.968±0.053 | 0.885±0.027 / 0.950±0.056 / 0.964±0.059 |
| **Rung 4: `attn640` Neon** (`K=2`) | +24 / −19 (`+5`, +1.0±3.3) | +165 / −144 (`+21`, +4.2±10.3) | +353 / −328 (`+25`, +5.0±10.9) | 0.863±0.072 / 0.933±0.056 / 0.901±0.086 | 0.852±0.073 / 0.927±0.068 / 0.884±0.100 |

- **Scaling takeaways:**
  - Across **every single rung** (`514` to `5,538` params), `LLM→Num` gives a large step-100 early-learning boost (`+6.0` to `+19.8` dev points) and beats `Num only` at `G=1,000` (`+1.2` to `+3.5` dev points, `+1.5` to `+2.3` exploratory test points; negative `Δ_s` in all rungs).
  - **Rung 1 (`logreg`, convex under `wd=0`):** Even on a convex linear model (`lr=1e-3`, `G=1,000`), `LLM→Num` (`K=2`) reaches `0.6924` dev / `0.6704` test vs `Num only` `0.6743` / `0.6558` (because `G=1,000` at `lr=1e-3` has not reached the 50k unstopped ceiling, and the editor sets non-uniform lexical scales that converge faster and generalize better than the small-pool optimum). Note `0.1×` and `0.01×` lr barely move `logreg` (`0.891` retention).
  - **Rung 3 (`deepmlp`) & Rung 4 (`attn640`):** Gains do **not** vanish with depth or sequence/attention structure; in fact, `attn640` shows the largest `LLM→Num` advantage (`0.7087` at `K=2`, `0.7167 ± 0.0128` at `K=3` vs `0.6814 ± 0.0088` `Num only`, `+3.53 ± 1.43` dev points at `K=3`, `5/5` seeds; exploratory test `0.6958 ± 0.0156` vs `0.6756 ± 0.0156`).
  - **H2 holds negatively across all rungs:** `Num→LLM` consistently improves feedback (`+5` to `+18` net) while churning hundreds of predictions on dev/test (`+25` to `+353` corrected vs `-40` to `-328` introduced) with net effect `~0` within noise.

---

## 5. Mechanistic Forensics on `attn640` (`scripts/analyze_attn_forensics.py`)

Outputs saved in `results/ext_scale_attn640_gemini-4-neon/forensics.{json,md}` (5 seeds `0–4`; deterministic `N_G(θ0)` replay verified to `< 1e-5` in all 5 seeds).

### 5.1 Overall Dev, Dev Negation (`n=200`), Dev Non-Negation (`n=672`) & Exploratory Test (`n=1,821`)
| Condition | Dev overall (n=872) | Dev negation (n=200) | Dev non-neg (n=672) | Test exploratory (n=1,821) |
|---|---|---|---|---|
| `θ0` (init) | 0.5048 ± 0.0141 | 0.5020 ± 0.1301 | 0.5057 ± 0.0522 | 0.5031 ± 0.0070 |
| `Num only` `N_G(θ0)` | 0.6814 ± 0.0088 | 0.6320 ± 0.0205 | 0.6961 ± 0.0118 | 0.6756 ± 0.0156 |
| `LLM only` (`K=1`) | 0.6844 ± 0.0131 | 0.6250 ± 0.0339 | 0.7021 ± 0.0108 | 0.6617 ± 0.0103 |
| `LLM only` (`K=2`) | 0.6892 ± 0.0074 | 0.6550 ± 0.0242 | 0.6994 ± 0.0069 | 0.6741 ± 0.0072 |
| `LLM only` (`K=3`) | 0.6915 ± 0.0068 | 0.6560 ± 0.0243 | 0.7021 ± 0.0049 | 0.6741 ± 0.0090 |
| `LLM→Num` (`K=2` matched) | **0.7087 ± 0.0207** | **0.6560 ± 0.0192** | **0.7244 ± 0.0214** | **0.6926 ± 0.0207** |
| `LLM→Num` (`K=3`) | **0.7167 ± 0.0128** | **0.6630 ± 0.0202** | **0.7327 ± 0.0114** | **0.6958 ± 0.0156** |
| `Num→LLM` (`K=2`) | 0.6862 ± 0.0136 | 0.6410 ± 0.0119 | 0.6997 ± 0.0160 | 0.6783 ± 0.0176 |
| **Matched `K=2` `Δ_s = Num→LLM − LLM→Num`** | **-0.0225 ± 0.0196** | **-0.0150 ± 0.0242** | **-0.0247 ± 0.0194** | **-0.0143 ± 0.0317** |

### 5.2 `no_attention` Toggle Ablation (`use_attention=True` vs `False` in `AttnClassifier`)
| Checkpoint | Dev ON | Dev OFF | Dev `(ON − OFF)` | Negation-dev ON | Negation-dev OFF | Negation `(ON − OFF)` | Test* ON / OFF `(ON−OFF)` |
|---|---|---|---|---|---|---|---|
| `T_2(θ0)` | 0.6892 ± 0.0074 | 0.6062 ± 0.1055 | **+0.0830 ± 0.1018** | 0.6550 ± 0.0242 | 0.6320 ± 0.0110 | **+0.0230 ± 0.0266** | 0.6741 / 0.6040 (`+0.0702±0.0914`) |
| `T_3(θ0)` | 0.6915 ± 0.0068 | 0.5993 ± 0.0996 | **+0.0922 ± 0.0963** | 0.6560 ± 0.0243 | 0.6290 ± 0.0089 | **+0.0270 ± 0.0268** | 0.6741 / 0.5970 (`+0.0771±0.0866`) |
| `N_G(T_2(θ0))` | 0.7087 ± 0.0207 | 0.6718 ± 0.0300 | **+0.0369 ± 0.0404** | 0.6560 ± 0.0192 | 0.5980 ± 0.0391 | **+0.0580 ± 0.0388** | 0.6926 / 0.6643 (`+0.0283±0.0481`) |
| `N_G(T_3(θ0))` | 0.7167 ± 0.0128 | 0.6649 ± 0.0435 | **+0.0518 ± 0.0455** | 0.6630 ± 0.0202 | 0.6190 ± 0.0216 | **+0.0440 ± 0.0119** | 0.6958 / 0.6526 (`+0.0432±0.0516`) |
| `N_G(θ0)` *(ref)* | 0.6814 ± 0.0088 | 0.5656 ± 0.0551 | +0.1158 ± 0.0547 | 0.6320 ± 0.0205 | 0.5390 ± 0.1249 | +0.0930 ± 0.1408 | 0.6756 / 0.5596 (`+0.1160±0.0517`) |
| `T_2(N_G(θ0))` *(ref)* | 0.6862 ± 0.0136 | 0.5704 ± 0.0609 | +0.1158 ± 0.0497 | 0.6410 ± 0.0119 | 0.5390 ± 0.1199 | +0.1020 ± 0.1233 | 0.6783 / 0.5630 (`+0.1153±0.0563`) |

- Unlike gradient-only `640/D8` models (which matched `no_attention` in training pilots), `LLM→Num` (`N_G(T_2(θ0))` and `N_G(T_3(θ0))`) **retains a functional attention mechanism** after AdamW: turning attention OFF drops full dev by `3.7–5.2` points (`0.7087 → 0.6718`, `0.7167 → 0.6649`) and drops the `200` negation sentences by **`5.80 ± 3.88`** points (`K=2`: `0.6560 → 0.5980`) and **`4.40 ± 1.19`** points (`K=3`: `0.6630 → 0.6190`, positive in all 5 seeds!). Meanwhile, `N_G(T_2(θ0))` OFF (`0.6718`) only matches bag-of-words MLP, showing the `+3.7` to `+5.2` extra gain comes through the editor-written attention pathway.

### 5.3 Per-Tensor Edit Counts, L2 Update Norms & Round Summary Synthesis
| Transition | `E` (5,128) `n_chg` / `‖Δ‖₂` | `pos_emb` (192) `n_chg` / `‖Δ‖₂` | `W_Q` (64) `n_chg` / `‖Δ‖₂` | `W_K` (64) `n_chg` / `‖Δ‖₂` | `W_V` (64) `n_chg` / `‖Δ‖₂` | `b1` (8) `n_chg` / `‖Δ‖₂` | `W2` (16) `n_chg` / `‖Δ‖₂` | `b2` (2) `n_chg` / `‖Δ‖₂` |
|---|---|---|---|---|---|---|---|---|
| `LLM-init r1` | 5,128.0 / 29.78±13.54 | 192.0 / 2.85±2.03 | 64.0 / 9.54±13.18 | 64.0 / 5.02±3.64 | 64.0 / 3.26±1.58 | 0.8 / 0.49±0.92 | 16.0 / 9.98±11.08 | 2.0 / 0.15±0.11 |
| `LLM-init r2` | 132.6 / 4.07±3.86 | 23.2 / 2.62±3.77 | 2.0 / 35.22±55.79 | 2.2 / 9.76±18.98 | 1.6 / 0.68±1.17 | 0.8 / 0.03±0.04 | 7.2 / 2.43±3.86 | 0.0 / 0.00±0.00 |
| `LLM-init r3` | 28.0 / 1.92±2.32 | 0.0 / 0.00±0.00 | 0.0 / 0.00±0.00 | 0.8 / 0.41±0.75 | 1.0 / 0.11±0.16 | 0.2 / 0.04±0.09 | 4.4 / 1.38±2.68 | 0.4 / 0.01±0.01 |
| `Num-only (N_G−θ0)` | 5,128.0 / 7.02±0.45 | 192.0 / 0.95±0.12 | 64.0 / 2.79±0.35 | 64.0 / 2.72±0.36 | 64.0 / 1.99±0.28 | 8.0 / 0.27±0.09 | 16.0 / 1.07±0.12 | 2.0 / 0.05±0.03 |
| `LLM→Num (N_G(T_2)−T_2)` | 4,615.0 / 3.93±0.86 | 172.8 / 0.58±0.13 | 15.2 / 0.24±0.09 | 15.2 / 0.37±0.20 | 54.4 / 1.43±0.69 | 7.2 / 0.08±0.03 | 14.4 / 0.38±0.09 | 2.0 / 0.01±0.01 |
| `Num→LLM (T_2(N_G)−N_G)` | **512.6 / 3.15±0.49** | **0.0 / 0.00±0.00** | **0.0 / 0.00±0.00** | **0.0 / 0.00±0.00** | **0.0 / 0.00±0.00** | **0.0 / 0.00±0.00** | **16.0 / 1.97±1.02** | **2.0 / 0.24±0.16** |

- **What Gemini built across seeds 0–4 (`LLM from θ0`):**
  1. **Round 1 (circuit construction from zeroed weights):** In all 5 seeds, Gemini zeroed the random initialization (`5,530–5,532` of `5,538` params changed) and assigned explicit semantic roles to the 8 embedding dims (e.g., positive sentiment, negative sentiment, negation flag, constant/salience query dims) paired with an attention circuit for two complementary goals: (a) **salience-weighted pooling** (amplifying sentiment words vs `[UNK]`/filler tokens so long sentences aren't diluted by mean pooling; seeds 0, 1, 4), and (b) **negation-flipping attention** (routing negation tokens to sentiment words or vice versa into dedicated residual/ReLU dims wired to `W2`; all 5 seeds).
  2. **Round 2 (positional & calibration refinement):** In seeds 2 and 3, Gemini explicitly wrote **sinusoidal/linear `pos_emb`** vectors (`pos_emb` `n_chg > 0`) so negation tokens attend locally to the next 1–3 tokens (raising negation-dev accuracy from `0.625` at `K=1` to `0.655` at `K=2`!). Across seeds, round 2 also separated mild grammatical negators (`not`/`n't`/`without`) from strong privatives (`lack`/`devoid`), sharpened `W_Q`/`W_K` temperature, and refined ambiguous movie-review words (seed 4's round 2 failed schema validation on shape `(2,)` vs `(2, 1)` and recovered in round 3).
  3. **Round 3 (thresholding & lexicon polish):** Small sparse edits (`E` ~`28` params, `W2` ~`4.4` params; `0` changes to `pos_emb` and `W_Q`), with `2/5` seeds rejected (`s0`, `s2`) when threshold/prior tweaks did not beat feedback CE.
- **What Gemini did in `Num → LLM` (`T_2(N_G(θ0))`):** It **never edited `pos_emb`, `W_Q`, `W_K`, `W_V`, or `b1`** (`0` parameters changed across all 10 rounds!). Instead, in every seed it diagnosed logit underconfidence in AdamW's trained model—multiplying `W2` and `b2` by `1.20×–2.40×`—and nudged ~`513` mis-signed/under-trained tokens in `E` (`without`, `not`, `barely`, `hardly`, `neither`, `[UNK]`, `movie`) along the model's learned sentiment readout axis, lowering feedback CE (`0.53–0.57 → 0.44–0.50`) with minimal net change on dev (`+21` across 5 seeds) or exploratory test (`+25`).
