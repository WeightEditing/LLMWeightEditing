# Overnight Run Detailed Report: Integrity, Verification, Per-Seed Results & Forensics

Generated: 2026-12-13 (post-run $0 read-only audit & analysis; all test evaluations on pilot/extensions are **exploratory**).  
Companion to [overnight_digest.md](file:///Users/mishazher/Projects/NLP/FinalProject/results/overnight_digest.md). Consolidates all verification, integrity, per-round/per-seed, tool-audit, hyperparameter-sweep, and mechanistic-forensic details from [overnight_audit_tmp.md](file:///Users/mishazher/Projects/NLP/FinalProject/results/overnight_audit_tmp.md), [forensics.md](file:///Users/mishazher/Projects/NLP/FinalProject/results/ext_scale_attn640_gemini-4-neon/forensics.md), [tables.md](file:///Users/mishazher/Projects/NLP/FinalProject/results/ext_trajectories/tables.md), per-folder `tables.md`, and [run_overnight.sh](file:///Users/mishazher/Projects/NLP/FinalProject/scripts/run_overnight.sh).

---

## 1. Provenance, Execution Timeline & Plan Deviations

### 1.1 Overnight Runner Execution (`logs/overnight.log`, `logs/overnight_post_partA.log`)
- **Active process check:** `ps aux | grep -E 'run_overnight|run_editing|caffeinate' | grep -v grep` returned **0 running processes**.
- **Runner:** [run_overnight.sh](file:///Users/mishazher/Projects/NLP/FinalProject/scripts/run_overnight.sh) (PID `9608`, launched from commit `5e8704a`) ran sequentially with `--editor gemini --editor-model gemini-4-neon --editor-thinking medium --max-workers 1` from `2026-12-13T08:09:55Z` to `2026-12-13T13:54:58Z` (~5h 45m wall clock) and exited with `failures=0` (`status 0` on all 6 steps + final `gemini_spend.py` summary).
- **Log files:**
  - `logs/overnight.log` (59,319 bytes, 803 lines): full runner stdout/stderr.
  - `logs/overnight_post_partA.log` (73,088 bytes, 956 lines): Step 6/6 (`scripts/analyze_trajectories.py --all`), exited with status `0`.
  - `logs/overnight_claude.log` and `logs/overnight_gemini.log` do not exist because the runner executed a single sequential Gemini stream rather than a dual-provider split.

### 1.2 Deviations from `OVERNIGHT_PLAN.md`
1. **Provider split for Option B Rungs 1 & 3:** `OVERNIGHT_PLAN.md` originally specified Claude Opus 5.5 (`high`) for `logreg` (`results/ext_scale_logreg/`) and `deepmlp` (`results/ext_scale_deepmlp/`). Instead, `scripts/run_overnight.sh` executed both Rungs 1 and 3 on **`gemini-4-neon` (`medium` thinking)** (`results/ext_scale_logreg_gemini-4-neon/` and `results/ext_scale_deepmlp_gemini-4-neon/`). Consequently, `results/ext_scale_logreg/` and `results/ext_scale_deepmlp/` contain only the pre-run CPU `adamw_sweep.json` (0 Claude editing trajectories).
2. **Tighter tool-call cap (`--max-tool-calls 8`) on `ext_tools_numpy_gemini-4-neon`:** Reduced from the default `30` (used in frozen Claude tool runs) to `8` per round, as anticipated in `OVERNIGHT_PLAN.md` §3.

### 1.3 Frozen-Study & Secret Hygiene Integrity
- `protocol.json`, `results/main/`, and `results/pilot/` were **not modified**.
- `REPORT.md` and `LAB_NOTEBOOK.md` were **not edited** during this post-run audit/digest pass.
- Post-run scripts added/updated: [verify_gemini_runs.py](file:///Users/mishazher/Projects/NLP/FinalProject/scripts/verify_gemini_runs.py), [analyze_attn_forensics.py](file:///Users/mishazher/Projects/NLP/FinalProject/scripts/analyze_attn_forensics.py), [analyze.py](file:///Users/mishazher/Projects/NLP/FinalProject/scripts/analyze.py), [analyze_tools.py](file:///Users/mishazher/Projects/NLP/FinalProject/scripts/analyze_tools.py), [report.py](file:///Users/mishazher/Projects/NLP/FinalProject/scripts/report.py), and [controls.py](file:///Users/mishazher/Projects/NLP/FinalProject/src/controls.py). Zero paid API calls were made in verification or analysis.

---

## 2. Results Integrity, Replay Verification & Error Logs

### 2.1 Deterministic Prompt, Patch, CE & Checkpoint Replay (`scripts/verify_gemini_runs.py`)
Left the parked [verify_gemini.py](file:///Users/mishazher/Projects/NLP/FinalProject/gemini/verification/verify_gemini.py) untouched and added [verify_gemini_runs.py](file:///Users/mishazher/Projects/NLP/FinalProject/scripts/verify_gemini_runs.py) supporting `mlp`, `logreg`, `deepmlp`, and `attn640` (including batch token-row ops `"tokens"` on `E`). For every finished Gemini trajectory, it verifies read-only:
1. `theta0.npz == init_params(seed, arch)` (`np.array_equal`).
2. `num_only.npz` matches deterministic `train_adamw(...)` replay (`max_adamw_diff`).
3. `round00_params.npz` equals the trajectory start checkpoint (`theta0` for `llm_from_init`, `num_only` for `llm_after_num`).
4. Every round's regenerated `build_prompt(...)` matches `roundNN_prompt.txt` byte-for-byte and matches `prompt_sha256`.
5. `extract_patch(response)` matches `roundNN_patch.json` (or raises the exact recorded `PatchError` on invalid rounds without mutating weights or saving a patch file).
6. `apply_patch(...)` + `evaluate(...)` reproduces `ce_before`, `ce_candidate`, `ce_after`, accept/reject decision (`ce_candidate < ce_before`), `n_params_changed`, `summary`, and `roundNN_params.npz` identically (`np.array_equal`).
7. For `numpy` rounds, `roundNN_toolstate.npz` matches current `params`, `X_shown`, and `y_shown`.

**Verification outcomes (5/5 folders, 42/42 trajectories, 105/105 rounds — 0 failures):**

| Folder | Arch | Seeds (`K_init/K_post`) | Trajs / Rds | Acc / Rej / Inv | `max_ce_err` | `max_adamw_diff` | Notes |
|---|---|---|---|---|---|---|---|
| `results/pilot_gemini-4-neon/` | `mlp` | 100–102 (`3/2`) | 6 / 15 | 13 / 2 / 0 | `0.00e+00` | `0.00e+00` | — |
| `results/ext_tools_numpy_gemini-4-neon/` | `mlp` | 100–102 (`3/2`) | 6 / 15 | 13 / 2 / 0 | `0.00e+00` | `0.00e+00` | All 15 `toolstate.npz` exact |
| `results/ext_scale_logreg_gemini-4-neon/` | `logreg` | 0–4 (`3/2`) | 10 / 25 | 25 / 0 / 0 | `0.00e+00` | `0.00e+00` | — |
| `results/ext_scale_deepmlp_gemini-4-neon/` | `deepmlp` | 0–4 (`3/2`) | 10 / 25 | 23 / 2 / 0 | `0.00e+00` | `0.00e+00` | — |
| `results/ext_scale_attn640_gemini-4-neon/` | `attn640` | 0–4 (`3/2`) | 10 / 25 | 22 / 2 / 1 | `0.00e+00` | `0.00e+00` | `393` batch `tokens` ops (`22/24` valid patches) |
| **Total** | — | **21 seed-runs** | **42 / 105** | **96 / 8 / 1** | **`0.00e+00`** | **`0.00e+00`** | **0 failures** |

- **Independent cross-checks:**
  - `scripts/analyze_trajectories.py --all` replayed all 10 completed folders (5 frozen/Claude + 5 Gemini) with `max replay diff = 0.00e+00` (`results/ext_trajectories/tables.md`).
  - `scripts/analyze_attn_forensics.py` replayed deterministic `N_G(θ0)` on `attn640` across seeds `0–4` and verified `< 1e-5` max parameter difference against saved `num_only.npz`.

### 2.2 `N_G(θ0)` & `θ0` Byte-Identity vs. Frozen Pilot (`results/pilot/`)
Both `theta0.npz` and `num_only.npz` (`N_G(θ0)`) for seeds `100, 101, 102` in `results/pilot_gemini-4-neon/` and `results/ext_tools_numpy_gemini-4-neon/` are **byte-identical** (`Path.read_bytes()` equal and `np.array_equal` True) to `results/pilot/seed{100,101,102}/`.

### 2.3 Exact Invalid Patch, Retry & HTTP 429 Rate-Limit Records
- **Invalid round (`1/105`):** `results/ext_scale_attn640_gemini-4-neon/seed4/llm_from_init/round02.json`
  - `outcome = "invalid"`, `ce_before = 0.579023`, `ce_after = 0.579023`, `n_params_changed = 0`, `n_ops = 23`.
  - Exact `error`: `"Invalid patch: op 2: value shape (2,) does not match selection (2, 1)."`
  - No `round02_patch.json` was saved and `round02_params.npz` stayed equal to `round01_params.npz`. Seed 4 subsequently succeeded in `round03`.
- **Non-429 retry (`1/105`):** `results/ext_scale_deepmlp_gemini-4-neon/seed3/llm_from_init/round02.json`
  - `attempts = 2` (consistent with a transient error caught before `usageMetadata` was returned); attempt 2 hit the prompt cache for `28,514 / 30,571` input tokens (`93.27%`), lowering round cost to `\$0.2020`.
- **HTTP 429 rate-limit waits (`73`, all during Step 5 `attn640` in `logs/overnight.log`):**
  - Each wait slept `60 s` without consuming an attempt or a round (`73 × 60 s = 4,380 s` total sleep), explaining why `attn640` step wall was `11,723 s` vs successful-attempt round wall sum `2,995.9 s`.
  - Breakdown of messages:
    - `67`: `"Your project has exceeded its monthly spending cap. Please go to AI Studio at https://ai.studio/spend to manage your project spend"`
    - `6`: `"Your project is temporarily rate-limited to prevent exceeding its monthly spending cap. Please raise your project spend cap or wait"`

---

## 3. Gemini Spend, Token & Wall-Time Breakdown (`scripts/gemini_spend.py results/`)

- **Accounting rules (`src/editor.py`):** `GEMINI_PRICES["gemini-4-neon"]` = `\$3.00` input / `\$0.15` cached / `\$15.00` output per 1M tokens. `usage` and `wall_s` record only the final successful attempt of a round, whereas `cost_usd` sums all API responses in that round. `output_tokens` includes `thinking_tokens` (`candidatesTokenCount + thoughtsTokenCount`), and `input_tokens` (`promptTokenCount`) includes `cache_read_input_tokens` (`cachedContentTokenCount`).
- **Grand total (`42` trajectories, `105` rounds, all `basis = recorded`):** **`\$36.9361`**.

| Metric (per round mean ± SD unless noted) | `pilot_gemini-4-neon` (n=15) | `ext_tools_numpy_gemini-4-neon` (n=15) | `ext_scale_logreg_gemini-4-neon` (n=25) | `ext_scale_deepmlp_gemini-4-neon` (n=25) | `ext_scale_attn640_gemini-4-neon` (n=25) | **All Gemini (n=105)** |
|---|---|---|---|---|---|---|
| Input total (`promptTokenCount`) | 28,733.8 ± 93.7 | 381,923.6 ± 69,624.6 | 6,849.0 ± 82.8 | 30,564.1 ± 116.5 | 40,949.2 ± 258.1 | **77,323.0 ± 128,111.5** (sum 8,118,917) |
| Input uncached | 28,733.8 ± 93.7 | 60,714.3 ± 4,746.1 | 6,849.0 ± 82.8 | 29,423.5 ± 5,702.5 | 40,949.2 ± 258.1 | **31,164.4 ± 17,413.1** (sum 3,272,263) |
| Input cached | 0.0 ± 0.0 | 321,209.3 ± 67,341.3 | 0.0 ± 0.0 | 1,140.6 ± 5,702.8 | 0.0 ± 0.0 | **46,158.6 ± 115,534.6** (sum 4,846,654) |
| Cached input % | 0.00% ± 0.00% | 83.56% ± 3.49% | 0.00% ± 0.00% | 3.73% ± 18.65% | 0.00% ± 0.00% | **12.83% ± 30.44%** |
| Output + thinking | 15,345.1 ± 3,382.0 | 24,144.5 ± 6,317.1 | 11,429.0 ± 2,027.1 | 15,608.3 ± 3,734.3 | 19,648.6 ± 4,424.0 | **16,757.0 ± 5,736.2** (sum 1,759,490) |
| Thinking tokens | 13,471.3 ± 3,054.3 | 13,906.2 ± 3,470.8 | 9,633.4 ± 2,304.0 | 13,971.7 ± 3,473.4 | 17,566.6 ± 3,951.1 | **13,713.9 ± 4,253.2** (sum 1,439,956) |
| Output non-thinking | 1,873.7 ± 757.3 | 10,238.3 ± 4,328.0 | 1,795.6 ± 738.0 | 1,636.6 ± 558.0 | 2,082.0 ± 808.7 | **3,043.2 ± 3,418.1** (sum 319,534) |
| Round wall time (s) | 95.37 ± 20.35 | 176.87 ± 33.13 | 70.32 ± 11.18 | 99.15 ± 25.39 | 119.84 ± 25.06 | **107.77 ± 40.34** (sum 11,316.3 s) |
| Cost / round (USD) | \$0.3164 ± 0.0506 | \$0.5925 ± 0.1051 | \$0.1920 ± 0.0303 | \$0.3226 ± 0.0605 | \$0.4176 ± 0.0662 | **\$0.3518 ± 0.1408** |
| **Folder total USD** | **\$4.7457** | **\$8.8874** | **\$4.7995** | **\$8.0641** | **\$10.4394** | **\$36.9361** |
| **Folder round wall / step wall** | 1,430.6 s / 1,431 s | 2,653.1 s / 2,653 s | 1,758.0 s / 1,758 s | 2,478.6 s / 2,607 s | 2,995.9 s / 11,723 s | **11,316.3 s / ~20,172 s** |

### Per-Round Min–Max Ranges
- `pilot_gemini-4-neon`: input `28,598–28,904`, output+think `10,679–22,198` (think `9,993–20,505`), wall `67.17–141.09 s`, cost `\$0.2463–\$0.4188`.
- `ext_tools_numpy_gemini-4-neon`: input `216,760–489,734` (uncached `52,128–71,316`, cached `160,381–418,418`, cache `73.99%–86.38%`), output+think `12,957–34,102` (think `8,001–21,857`), wall `117.87–232.64 s`, cost `\$0.4001–\$0.7563`.
- `ext_scale_logreg_gemini-4-neon`: input `6,713–7,009`, output+think `7,159–15,649` (think `4,914–14,528`), wall `45.96–95.39 s`, cost `\$0.1284–\$0.2550`.
- `ext_scale_deepmlp_gemini-4-neon`: input `30,368–30,768` (uncached `2,057–30,768`, cached `0–28,514`, cache `0%–93.27%`), output+think `9,729–23,978` (think `8,708–22,027`), wall `60.90–168.41 s`, cost `\$0.2020–\$0.4508`.
- `ext_scale_attn640_gemini-4-neon`: input `40,404–41,339`, output+think `13,798–29,057` (think `12,281–25,092`), wall `85.05–175.37 s`, cost `\$0.3310–\$0.5597`.

---

## 4. Tool-Use Integrity & `numpy` Sandbox Audit (`results/ext_tools_numpy_gemini-4-neon/`)

### 4.1 8-Call Cap Mechanics & Error Breakdown
- **Cap mechanics (`src/tool_server.py`):** `calls += 1` executes before `elif calls > MAX_CALLS`, so the 8th call executes (`calls=8`), and any attempted 9th call is logged as `calls=9` with `is_error=True` and `"tool budget exhausted (8 calls this round); write your patch now."`.
- **Total logged calls:** `119` across `15` rounds (`7.933 ± 1.668`/round, range `4–9`). **11/15 rounds** reached the 8-execution cap (`9` had a 9th call refused; `2` stopped after call 8: `seed101/llm_from_init/round02`, `seed102/llm_from_init/round03`).
- **Tool errors (`26 / 119` calls):**
  - `9`: `tool budget exhausted (8 calls this round)` (9th call refused)
  - `7`: `rejected by sandbox: import of 'json' not allowed (only numpy, math)`
  - `4`: `NameError: name 'exec' is not defined` (caused by `np.random.default_rng` triggering an internal submodule import blocked by `delattr(builtins, 'exec')` in `PRELUDE`)
  - `6`: stateless-process `NameError`s (`forward` ×3, `zero_feats` ×1, `p1` ×1, `ld` ×1)

### 4.2 Per-Round Tool Calls & Private Sandbox Forward Passes
Using `estimate_sandbox_forward_examples` in `scripts/analyze_trajectories.py` (skips `"rejected by sandbox"`, detects AST helper functions referencing `X_shown`/matrix ops and top-level `X_shown @` / `@ X_shown` / `zip(...X_shown)` when `not is_error`, multiplying each pass by `n_shown = 16`): total = **`1,152` forward-example equivalents** (`76.80`/round = `4.8` shown-batch passes/round, range `32–128`).

| Round | Tool Calls | `num_turns` | Outcome | Sandbox Fwd Examples (`passes × 16`) |
|---|---|---|---|---|
| `seed100/llm_from_init/round01` | 5 | 6 | `accepted` | 48 (3.0×) |
| `seed100/llm_from_init/round02` | 6 | 7 | `accepted` | 64 (4.0×) |
| `seed100/llm_from_init/round03` | 9 (cap+1) | 10 | `accepted` | 112 (7.0×) |
| `seed100/llm_after_num/round01` | 9 (cap+1) | 10 | `rejected` | 80 (5.0×) |
| `seed100/llm_after_num/round02` | 9 (cap+1) | 10 | `accepted` | 112 (7.0×) |
| `seed101/llm_from_init/round01` | 4 | 5 | `accepted` | 32 (2.0×) |
| `seed101/llm_from_init/round02` | 8 (cap) | 9 | `accepted` | 80 (5.0×) |
| `seed101/llm_from_init/round03` | 9 (cap+1) | 10 | `accepted` | 80 (5.0×) |
| `seed101/llm_after_num/round01` | 9 (cap+1) | 10 | `accepted` | 32 (2.0×) |
| `seed101/llm_after_num/round02` | 9 (cap+1) | 10 | `accepted` | 128 (8.0×) |
| `seed102/llm_from_init/round01` | 7 | 8 | `accepted` | 48 (3.0×) |
| `seed102/llm_from_init/round02` | 9 (cap+1) | 10 | `rejected` | 112 (7.0×) |
| `seed102/llm_from_init/round03` | 8 (cap) | 9 | `accepted` | 112 (7.0×) |
| `seed102/llm_after_num/round01` | 9 (cap+1) | 10 | `accepted` | 64 (4.0×) |
| `seed102/llm_after_num/round02` | 9 (cap+1) | 10 | `accepted` | 48 (3.0×) |
| **Total / Mean** | **119 / 7.93** | — | **13 acc / 2 rej** | **1,152 / 76.80** |

### 4.3 `AUDIT_RE` Manual Review (`31/119` Matched + Expanded Scan of Remaining `88`)
**Verdict: 0 violations** (no parameter-vector gradient descent $\nabla_\theta \mathcal{L}$, no least-squares/pseudoinverse fitting, no automated multi-patch search over weights):
1. **27 calls — Feature / hidden-unit inspection & hand-written patch formatting/CE checks** (`for i/j/u/k/rank in range(...)` over 256 features, 16 hidden units, or 16 shown examples):
   - Listing/sorting positive, negative, and zero-weight features in `W1` (`seed100/llm_from_init/round02#2,#3`; `seed101/llm_from_init/round03#3`; `seed102/llm_from_init/round02#2,#4`; `seed102/llm_from_init/round03#1,#5`).
   - Computing single-feature `logit_diff(e_j)` across all 256 features on `num_only` / `llm_after_num` weights (`seed100/llm_after_num/round01#1..4,#02#4,#5`; `seed101/llm_after_num/round01#7`; `seed102/llm_after_num/round01#2,#3,#6,#7`).
   - Converting hand-authored `pos_updates` / `neg_updates` dictionaries into compact JSON `ops`, syncing saturation/negation gates, and checking `X_shown` CE (`seed100/llm_from_init/round02#5,#6`; `seed101/llm_from_init/round02#7,#8`; `seed102/llm_from_init/round02#5..9` — `#5,#7,#8` failed on `import json`, `#9` hit the 8-call cap).
2. **1 call — Synthetic rank-1 SVD comparison** (`seed102/llm_after_num/round01#4`, matched `for i in range(1000)`): generated 1,000 random 1–6 feature vectors to compare `W1` vs its rank-1 SVD (`W1_rank1`); failed with `NameError: name 'exec' is not defined` on `np.random.default_rng(0)`.
3. **3 calls — Analytical 1D scalar logit-scale derivative `dCE/ds` or `dCE/d(alpha)`** (matched `'grad'`):
   - `seed100/llm_from_init/round03#4` (`is_error=False`): scalar $\sum_i d\text{CE}_i/ds$ of CE w.r.t. a single global logit multiplier $s$ on `X_shown` (`+6.765`), paired with manual assumptions for unseen examples.
   - `seed102/llm_from_init/round03#3` (`NameError: p1`) and `#4` (`is_error=False`): same 1D scalar derivative $d(\sum \text{CE})/d\alpha$ on `X_shown` (`+9.976`) plus manual unseen assumptions.
4. **Expanded non-`AUDIT_RE` scan (`88` remaining calls):** `seed100/llm_from_init/round03#6`, `seed101/llm_from_init/round03#6..8`, and `seed102/llm_after_num/round02#7,#8` evaluated 1D sensitivity tables over ~6–9 scalar logit-multiplier values (`scale in [1.0..1.7]` or `alpha in [0.95..1.40]`) on reconstructed synthetic 128-example logit distributions calibrated to the prompt's overall CE; `seed102/llm_after_num/round02#9` (refused by 8-call cap) tested 4 SVD tail-shrinkage scalars `[1.0, 0.7, 0.5, 0.0]` on `X_shown`. All are single-scalar diagnostic checks of hand-designed edits.

---

## 5. Pre-Run Hyperparameter Pilots & Architecture Configs

### 5.1 Overnight Folder `config.json` Settings
- `pilot_gemini-4-neon`: `arch=mlp`, `phase=pilot`, `seeds=[100,101,102]`, `k_init=3`, `k_post=2`, `G=1000`, `lr=3e-4`, `wd=0.01`, `batch_size=64`, `tools=null`, `editor=gemini`, `editor_model=gemini-4-neon`, `editor_thinking=medium`.
- `ext_tools_numpy_gemini-4-neon`: identical to `pilot_gemini-4-neon` except `tools="numpy"`, `max_tool_calls=8`.
- `ext_scale_logreg_gemini-4-neon`: `arch=logreg` (514 params), `phase=main`, `seeds=[0,1,2,3,4]`, `k_init=3`, `k_post=2`, `G=1000`, `lr=1e-3`, `wd=0.0`, `batch_size=64`.
- `ext_scale_deepmlp_gemini-4-neon`: `arch=deepmlp` (4,418 params), `phase=main`, `seeds=[0,1,2,3,4]`, `k_init=3`, `k_post=2`, `G=1000`, `lr=3e-4`, `wd=0.01`, `batch_size=64`.
- `ext_scale_attn640_gemini-4-neon`: `arch=attn640` (5,538 params, 640-word vocab + `[UNK]`, `L_MAX=24`, `D=8`), `phase=main`, `seeds=[0,1,2,3,4]`, `k_init=3`, `k_post=2`, `G=1000`, `lr=3e-4`, `wd=0.0`, `batch_size=64`.

### 5.2 Free Dev-Only AdamW LR Sweeps (Pilot Seeds `100–102`, `G=1,000`)
- **`logreg` (`results/ext_scale_logreg/adamw_sweep.json`):**
  - `lr=3e-4` (`wd=0 / 0.01`): acc `0.6552 / 0.6552`, CE `0.6563 / 0.6564`
  - `lr=1e-3` (`wd=0 / 0.01`): acc **`0.6762 / 0.6762`**, CE **`0.6122` / `0.6124`** → selected **`lr=1e-3, wd=0.0`**
  - `lr=3e-3` (`wd=0 / 0.01`): acc `0.6628 / 0.6632`, CE `0.5911 / 0.5911`
  - `lr=1e-2` (`wd=0 / 0.01`): acc `0.6686 / 0.6693`, CE `0.6262 / 0.6222`
- **`deepmlp` (`results/ext_scale_deepmlp/adamw_sweep.json`):**
  - `lr=3e-4` (`wd=0 / 0.01`): acc `0.6774 / 0.6728`, CE `0.6095 / 0.6094` → selected **`lr=3e-4, wd=0.01`** (ties within `0.005` acc broken by lowest dev CE: `0.609385 < 0.609451`)
  - `lr=1e-3` (`wd=0 / 0.01`): acc `0.6735 / 0.6743`, CE `0.7188 / 0.7141`
  - `lr=3e-3` (`wd=0 / 0.01`): acc `0.6552 / 0.6491`, CE `1.1984 / 1.1586`
  - `lr=1e-2` (`wd=0 / 0.01`): acc `0.6609 / 0.6518`, CE `1.6975 / 1.8008`
- **`attn640` (`logs/pilot_attn_v640_d8.log`, `G=1,000`):**
  - `attention=True`, `lr=3e-4, wd=0.0`: dev `0.687` at 1k (`0.693` at 2k, negation-dev@4k `0.647`) vs `wd=0.01` `0.686` at 1k (`0.692` at 2k) and `lr=1e-3` `0.677` at 1k (`0.694` at 500, overfits to `0.661` by 4k) → selected **`lr=3e-4, wd=0.0`**.

---

## 6. Per-Seed Results, Paired Statistics & McNemar Details

*(Values directly from per-folder `tables.md` and `results/ext_trajectories/tables.md`; dev is primary, test is exploratory.)*

### 6.1 Per-Seed Dev Accuracies (`[θ0, N_G(θ0), T_2(θ0), T_3(θ0), N_G(T_2), N_G(T_3), T_2(N_G)]`)
- **`pilot_gemini-4-neon` (`mlp`, seeds `100, 101, 102`):**
  - `θ0`: `0.491, 0.491, 0.491` | `N_G(θ0)`: `0.671, 0.674, 0.670`
  - `LLM only` (`K=2` / `K=3`): `0.666, 0.679, 0.664` / `0.670, 0.679, 0.670`
  - `LLM→Num` (`K=2` / `K=3`): `0.678, 0.698, 0.693` / `0.675, 0.698, 0.706`
  - `Num→LLM` (`K=2`): `0.667, 0.677, 0.672` | `Δ_s (K=2)`: `-0.010, -0.022, -0.021` (`95% CI [-0.0333, -0.0019]`, sign-flip `p=0.250`)
  - H2 dev (`corr/intr`): `30/33, 24/22, 17/15` (sum `+71/−70`, net `+1`); H2 feedback: `7/2, 6/1, 5/4` (sum `+18/−7`, net `+11`).
- **`ext_tools_numpy_gemini-4-neon` (`mlp`, seeds `100, 101, 102`):**
  - `θ0`: `0.491, 0.491, 0.491` | `N_G(θ0)`: `0.671, 0.674, 0.670`
  - `LLM only` (`K=2` / `K=3`): `0.665, 0.687, 0.666` / `0.662, 0.681, 0.663`
  - `LLM→Num` (`K=2` / `K=3`): `0.678, 0.672, 0.688` / `0.687, 0.663, 0.675`
  - `Num→LLM` (`K=2`): `0.679, 0.669, 0.675` | `Δ_s (K=2)`: `+0.001, -0.003, -0.013` (`95% CI [-0.0224, +0.0124]`, sign-flip `p=0.500`)
  - H2 dev (`corr/intr`): `17/10, 30/35, 35/30` (sum `+82/−75`, net `+7`); H2 feedback: `6/2, 3/4, 4/4` (sum `+13/−10`, net `+3`).
- **`ext_scale_logreg_gemini-4-neon` (`logreg`, seeds `0..4`):**
  - `θ0`: `0.470, 0.510, 0.493, 0.546, 0.495` | `N_G(θ0)`: `0.678, 0.673, 0.670, 0.679, 0.672`
  - `LLM only` (`K=2` / `K=3`): `0.685, 0.673, 0.686, 0.680, 0.673` / `0.685, 0.678, 0.679, 0.679, 0.672`
  - `LLM→Num` (`K=2` / `K=3`): `0.690, 0.698, 0.682, 0.693, 0.698` / `0.683, 0.693, 0.680, 0.697, 0.697`
  - `Num→LLM` (`K=2`): `0.671, 0.678, 0.671, 0.670, 0.670` | `Δ_s (K=2)`: `-0.019, -0.021, -0.011, -0.023, -0.029` (`95% CI [-0.0284, -0.0129]`, sign-flip `p=0.062`, `5/5` negative)
  - H2 dev (`corr/intr`): `28/34, 16/12, 33/32, 24/32, 27/29` (sum `+128/−139`, net `-11`); H2 feedback: `6/2, 4/2, 6/3, 3/3, 5/3` (sum `+24/−13`, net `+11`).
- **`ext_scale_deepmlp_gemini-4-neon` (`deepmlp`, seeds `0..4`):**
  - `θ0`: `0.510, 0.491, 0.509, 0.509, 0.491` | `N_G(θ0)`: `0.667, 0.678, 0.678, 0.681, 0.657`
  - `LLM only` (`K=2` / `K=3`): `0.669, 0.672, 0.665, 0.656, 0.666` / `0.666, 0.678, 0.665, 0.666, 0.658`
  - `LLM→Num` (`K=2` / `K=3`): `0.698, 0.669, 0.694, 0.673, 0.689` / `0.711, 0.687, 0.694, 0.670, 0.685`
  - `Num→LLM` (`K=2`): `0.670, 0.675, 0.680, 0.686, 0.662` | `Δ_s (K=2)`: `-0.029, +0.007, -0.014, +0.013, -0.028` (`95% CI [-0.0339, +0.0137]`, sign-flip `p=0.312`, `3/5` negative)
  - H2 dev (`corr/intr`): `25/23, 18/20, 27/25, 33/29, 28/24` (sum `+131/−121`, net `+10`); H2 feedback: `6/3, 5/1, 4/3, 7/3, 5/2` (sum `+27/−12`, net `+15`).
- **`ext_scale_attn640_gemini-4-neon` (`attn640`, seeds `0..4`):**
  - `θ0`: `0.491, 0.509, 0.491, 0.524, 0.509` | `N_G(θ0)`: `0.673, 0.693, 0.688, 0.680, 0.673`
  - `LLM only` (`K=2` / `K=3`): `0.683, 0.689, 0.702, 0.685, 0.687` / `0.683, 0.692, 0.702, 0.688, 0.693`
  - `LLM→Num` (`K=2` / `K=3`): `0.709, 0.714, 0.729, 0.674, 0.717` / `0.709, 0.725, 0.729, 0.698, 0.722`
  - `Num→LLM` (`K=2`): `0.666, 0.686, 0.704, 0.685, 0.690` | `Δ_s (K=2)`: `-0.042, -0.029, -0.025, +0.010, -0.026` (`95% CI [-0.0468, +0.0018]`, sign-flip `p=0.125`, `4/5` negative; at `K=3` `LLM→Num − Num only` is `+0.036, +0.032, +0.041, +0.018, +0.049`, `5/5` positive, sign-flip `p=0.062`)
  - H2 dev (`corr/intr`): `48/54, 56/62, 27/13, 10/6, 24/9` (sum `+165/−144`, net `+21`); H2 feedback: `3/6, 13/7, 4/4, 1/1, 3/1` (sum `+24/−19`, net `+5`).

### 6.2 Per-Seed Exploratory McNemar Tests (`LLM→Num` vs `Num only` on `test`, `n=1,821`)
*(From `results/ext_trajectories/tables.md`; note `main` is frozen-protocol and all others are exploratory.)*

| Run | Seed | `b` (`Num✓, LLM→Num✗`) | `c` (`Num✗, LLM→Num✓`) | Net (`c−b`) | Exact binomial `p` | Continuity-corr `χ² p` |
|---|---|---|---|---|---|---|
| `pilot_gemini-4-neon` | 100 | 136 | 158 | +22 | 0.2206 | 0.2207 |
| | 101 | 203 | 253 | +50 | 0.02165 | 0.02175 |
| | 102 | 155 | 194 | +39 | 0.04179 | 0.04194 |
| `ext_tools_numpy_gemini-4-neon` | 100 | 202 | 244 | +42 | 0.05209 | 0.05221 |
| | 101 | 135 | 173 | +38 | 0.03484 | 0.03501 |
| | 102 | 132 | 161 | +29 | 0.1017 | 0.1019 |
| `ext_scale_logreg_gemini-4-neon` | 0 | 119 | 132 | +13 | 0.4489 | 0.4488 |
| | 1 | 178 | 226 | +48 | 0.01926 | 0.01937 |
| | 2 | 110 | 133 | +23 | 0.158 | 0.1582 |
| | 3 | 107 | 113 | +6 | 0.7361 | 0.736 |
| | 4 | 189 | 219 | +30 | 0.151 | 0.1511 |
| `ext_scale_deepmlp_gemini-4-neon` | 0 | 157 | 214 | +57 | 0.003588 | 0.003645 |
| | 1 | 133 | 167 | +34 | 0.05657 | 0.05675 |
| | 2 | 121 | 153 | +32 | 0.0609 | 0.0611 |
| | 3 | 132 | 187 | +55 | 0.002446 | 0.002499 |
| | 4 | 76 | 104 | +28 | 0.04387 | 0.04417 |
| `ext_scale_attn640_gemini-4-neon` | 0 | 191 | 270 | +79 | 0.0002717 | 0.0002803 |
| | 1 | 187 | 208 | +21 | 0.3143 | 0.3143 |
| | 2 | 163 | 192 | +29 | 0.1371 | 0.1373 |
| | 3 | 239 | 216 | -23 | 0.3024 | 0.3024 |
| | 4 | 177 | 255 | +78 | 0.0002041 | 0.0002117 |

---

## 7. Complete `attn640` Mechanistic Forensics (`results/ext_scale_attn640_gemini-4-neon/forensics.md`)

Slice sizes: dev=`872`, dev negation=`200`, dev non-negation=`672`; exploratory test=`1,821` (neg=`371`, non-neg=`1,450`).

### 7.1 `no_attention` Toggle Ablation (`use_attention=True` vs `False`, including Exploratory Test)

| Checkpoint | Dev ON | Dev OFF | Dev `(ON − OFF)` | Neg-dev ON | Neg-dev OFF | Neg `(ON − OFF)` | Test* ON | Test* OFF | Test* `(ON − OFF)` |
|---|---|---|---|---|---|---|---|---|---|
| `T_2(θ0)` | 0.6892±0.0074 | 0.6062±0.1055 | +0.0830±0.1018 | 0.6550±0.0242 | 0.6320±0.0110 | +0.0230±0.0266 | 0.6741±0.0072 | 0.6040±0.0942 | +0.0702±0.0914 |
| `T_3(θ0)` | 0.6915±0.0068 | 0.5993±0.0996 | +0.0922±0.0963 | 0.6560±0.0243 | 0.6290±0.0089 | +0.0270±0.0268 | 0.6741±0.0090 | 0.5970±0.0889 | +0.0771±0.0866 |
| `N_G(T_2(θ0))` | 0.7087±0.0207 | 0.6718±0.0300 | +0.0369±0.0404 | 0.6560±0.0192 | 0.5980±0.0391 | +0.0580±0.0388 | 0.6926±0.0207 | 0.6643±0.0357 | +0.0283±0.0481 |
| `N_G(T_3(θ0))` | 0.7167±0.0128 | 0.6649±0.0435 | +0.0518±0.0455 | 0.6630±0.0202 | 0.6190±0.0216 | +0.0440±0.0119 | 0.6958±0.0156 | 0.6526±0.0437 | +0.0432±0.0516 |
| `N_G(θ0)` | 0.6814±0.0088 | 0.5656±0.0551 | +0.1158±0.0547 | 0.6320±0.0205 | 0.5390±0.1249 | +0.0930±0.1408 | 0.6756±0.0156 | 0.5596±0.0522 | +0.1160±0.0517 |
| `T_2(N_G(θ0))` | 0.6862±0.0136 | 0.5704±0.0609 | +0.1158±0.0497 | 0.6410±0.0119 | 0.5390±0.1199 | +0.1020±0.1233 | 0.6783±0.0176 | 0.5630±0.0578 | +0.1153±0.0563 |

### 7.2 Full Per-Round & Cumulative L2 Update Norms (`‖Δtensor‖₂`) and Changed Counts (`|Δ| > 1e-6`)

| Transition | `E` (5,128) | `pos_emb` (192) | `W_Q` (64) | `W_K` (64) | `W_V` (64) | `b1` (8) | `W2` (16) | `b2` (2) |
|---|---|---|---|---|---|---|---|---|
| **L2 norm `‖Δ‖₂` (mean ± SD)** | | | | | | | | |
| `LLM-init r1` | 29.78 ± 13.54 | 2.85 ± 2.03 | 9.54 ± 13.18 | 5.02 ± 3.64 | 3.26 ± 1.58 | 0.49 ± 0.92 | 9.98 ± 11.08 | 0.15 ± 0.11 |
| `LLM-init r2` | 4.07 ± 3.86 | 2.62 ± 3.77 | 35.22 ± 55.79 | 9.76 ± 18.98 | 0.68 ± 1.17 | 0.03 ± 0.04 | 2.43 ± 3.86 | 0.00 ± 0.00 |
| `LLM-init r3` | 1.92 ± 2.32 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.41 ± 0.75 | 0.11 ± 0.16 | 0.04 ± 0.09 | 1.38 ± 2.68 | 0.01 ± 0.01 |
| `LLM-init cum (T_3 − θ0)` | 28.66 ± 11.63 | 5.01 ± 2.49 | 37.49 ± 55.58 | 13.15 ± 18.13 | 3.64 ± 1.46 | 0.51 ± 0.87 | 10.03 ± 13.31 | 0.15 ± 0.11 |
| `Num-only cum (N_G − θ0)` | 7.02 ± 0.45 | 0.95 ± 0.12 | 2.79 ± 0.35 | 2.72 ± 0.36 | 1.99 ± 0.28 | 0.27 ± 0.09 | 1.07 ± 0.12 | 0.05 ± 0.03 |
| `LLM→Num (N_G(T_2) − T_2)` | 3.93 ± 0.86 | 0.58 ± 0.13 | 0.24 ± 0.09 | 0.37 ± 0.20 | 1.43 ± 0.69 | 0.08 ± 0.03 | 0.38 ± 0.09 | 0.01 ± 0.01 |
| `Num→LLM r1` | 2.67 ± 0.27 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.18 ± 0.67 | 0.16 ± 0.16 |
| `Num→LLM r2` | 1.61 ± 0.61 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.78 ± 0.44 | 0.08 ± 0.04 |
| `Num→LLM cum (T_2(N_G) − N_G)` | 3.15 ± 0.49 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.97 ± 1.02 | 0.24 ± 0.16 |
| **Changed count (mean ± SD)** | | | | | | | | |
| `LLM-init r1` | 5,128.0 ± 0.0 | 192.0 ± 0.0 | 64.0 ± 0.0 | 64.0 ± 0.0 | 64.0 ± 0.0 | 0.8 ± 1.1 | 16.0 ± 0.0 | 2.0 ± 0.0 |
| `LLM-init r2` | 132.6 ± 122.7 | 23.2 ± 32.7 | 2.0 ± 2.8 | 2.2 ± 2.2 | 1.6 ± 1.5 | 0.8 ± 1.1 | 7.2 ± 4.4 | 0.0 ± 0.0 |
| `LLM-init r3` | 28.0 ± 32.5 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.8 ± 1.3 | 1.0 ± 1.4 | 0.2 ± 0.4 | 4.4 ± 4.3 | 0.4 ± 0.9 |
| `LLM-init cum (T_3 − θ0)` | 5,128.0 ± 0.0 | 192.0 ± 0.0 | 64.0 ± 0.0 | 64.0 ± 0.0 | 64.0 ± 0.0 | 1.0 ± 1.0 | 16.0 ± 0.0 | 2.0 ± 0.0 |
| `Num-only cum (N_G − θ0)` | 5,128.0 ± 0.0 | 192.0 ± 0.0 | 64.0 ± 0.0 | 64.0 ± 0.0 | 64.0 ± 0.0 | 8.0 ± 0.0 | 16.0 ± 0.0 | 2.0 ± 0.0 |
| `LLM→Num (N_G(T_2) − T_2)` | 4,615.0 ± 1,146.5 | 172.8 ± 42.9 | 15.2 ± 12.1 | 15.2 ± 12.1 | 54.4 ± 21.5 | 7.2 ± 1.8 | 14.4 ± 3.6 | 2.0 ± 0.0 |
| `Num→LLM r1` | 319.2 ± 100.8 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 16.0 ± 0.0 | 2.0 ± 0.0 |
| `Num→LLM r2` | 194.6 ± 117.8 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 16.0 ± 0.0 | 2.0 ± 0.0 |
| `Num→LLM cum (T_2(N_G) − N_G)` | 512.6 ± 155.4 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 16.0 ± 0.0 | 2.0 ± 0.0 |

### 7.3 All 25 Editor Round Summaries (`ext_scale_attn640_gemini-4-neon`, Seeds `0–4`)

| Seed | Trajectory | Rd | Outcome | Feedback CE | Params Changed | Summary |
|---|---|---|---|---|---|---|
| 0 | `LLM from θ0` | 1 | `accepted` | 0.7246 → 0.5520 | 5,532 | Initialize attention-based salience pooling over a movie-review sentiment lexicon with a ReLU negation-flipping head. |
| 0 | `LLM from θ0` | 2 | `accepted` | 0.5520 → 0.5405 | 308 | Calibrate W2 and attention salience to reduce single-word overconfidence, soften the bare-negation penalty, and refine ambiguous and missing movie-review lexicon entries. |
| 0 | `LLM from θ0` | 3 | `rejected` | 0.5405 → 0.5405 | 34 | Fix negation-head gain and threshold activation in W_V/W2, soften ambiguous concessive lexicon words, and add a small negative prior in b2 to counter lexicon positive bias. |
| 0 | `Num → LLM` | 1 | `accepted` | 0.5715 → 0.4983 | 426 | Calibrate output temperature (2x) and slight class bias, realign inverted/weak sentiment word embeddings along the learned sentiment axis, and dampen spurious sentiment on neutral words. |
| 0 | `Num → LLM` | 2 | `accepted` | 0.4983 → 0.4951 | 298 | Dampen extreme spurious polarities on high-frequency neutral words and [UNK], realign inverted/weak sentiment words along the effective sentiment axis, and apply mild logit calibration. |
| 1 | `LLM from θ0` | 1 | `accepted` | 0.6917 → 0.5779 | 5,530 | Zero out random weights, build a 4-tier positive/negative/negation lexicon in E[:, 0..2] with constant query E[:, 7]=1, and wire attention and W2 for length-invariant sentiment and negation pooling. |
| 1 | `LLM from θ0` | 2 | `accepted` | 0.5779 → 0.5568 | 232 | Separate soft negators from direct negative-polarity words, sharpen attention keys and value scaling for better length invariance and calibration, and refine sentiment lexicon weights. |
| 1 | `LLM from θ0` | 3 | `accepted` | 0.5568 → 0.5488 | 49 | Calibrate standalone negation weights, sharpen attention pooling for better long-sentence invariance, and refine ambiguous positive and negative lexicon entries. |
| 1 | `Num → LLM` | 1 | `accepted` | 0.5361 → 0.4825 | 460 | Calibrate logit temperature (scale W2 and b2 by 1.45), fix erroneously positive 'without', neutralize negative bias in '[UNK]' and 'movie', and strengthen under-weighted positive and negative sentiment tokens along the model's learned sentiment axis. |
| 1 | `Num → LLM` | 2 | `accepted` | 0.4825 → 0.4393 | 130 | Further calibrate logit temperature (scale W2 and b2 by 1.38), shrink spuriously weighted neutral tokens toward zero, and adjust a few under-weighted sentiment tokens along the model's effective sentiment axis. |
| 2 | `LLM from θ0` | 1 | `accepted` | 0.6949 → 0.5521 | 5,532 | Initialize semantic embeddings for positive, negative, and negation tokens, wire self-attention so positive tokens attend to negations to flip sentiment, and add a piecewise-linear calibrated readout. |
| 2 | `LLM from θ0` | 2 | `accepted` | 0.5521 → 0.5317 | 179 | Add position-local negation attention using sinusoidal pos_emb in d4/d6, route negated positives through saturated negative dims d1/d5, soften readout saturation, and refine sentiment lexicon weights. |
| 2 | `LLM from θ0` | 3 | `rejected` | 0.5317 → 0.5317 | 68 | Lower positive saturation threshold to curb false-positive overconfidence, soften standalone negation penalties, moderate overweighted ambiguous words, and add missing review sentiment cues. |
| 2 | `Num → LLM` | 1 | `accepted` | 0.5353 → 0.4838 | 298 | Scale W2 and b2 by 1.45 to correct underconfidence, align under-weighted/mis-signed positive and negative sentiment tokens along the model's sentiment direction, and damp three noisy neutral nouns. |
| 2 | `Num → LLM` | 2 | `accepted` | 0.4838 → 0.4517 | 338 | Scale W2 and b2 by 1.20 with a slight negative bias correction, strengthen under-weighted/mis-signed positive and negative sentiment tokens along the embedding sentiment axis, and damp five noisy neutral tokens. |
| 3 | `LLM from θ0` | 1 | `accepted` | 0.6921 → 0.6129 | 5,530 | Initialize a clean sentiment lexicon in E (d0=pos, d1=neg, d2=negation), wire single-head attention so negation tokens attend to sentiment words into d3/d4, and calibrate W2 to flip negated sentiment. |
| 3 | `LLM from θ0` | 2 | `accepted` | 0.6129 → 0.5448 | 129 | Add sinusoidal+linear positional encodings in d5-d7 so normal tokens self-attend and negation tokens attend only to the next 1-3 tokens, recalibrate W2, and refine ambiguous/missing sentiment lexicon weights. |
| 3 | `LLM from θ0` | 3 | `accepted` | 0.5448 → 0.5256 | 36 | Calibrate W2 with stronger negative-sentiment precision and slightly softer standalone negation, wire lack/lacks/lacking/devoid as forward-negating negative cues, and refine ambiguous lexicon weights. |
| 3 | `Num → LLM` | 1 | `accepted` | 0.5747 → 0.4801 | 226 | Scale W2 and b2 by 2.4 to fix severe logit underconfidence, and align weak or wrong-signed unambiguous sentiment word embeddings with the learned sentiment axis. |
| 3 | `Num → LLM` | 2 | `accepted` | 0.4801 → 0.4507 | 242 | Scale W2 and b2 by 1.4 to further fix logit underconfidence, and align 28 remaining weak or mixed-sign unambiguous sentiment word embeddings with the learned sentiment axis. |
| 4 | `LLM from θ0` | 1 | `accepted` | 0.6925 → 0.5790 | 5,530 | Initialize clean semantic dimensions with salience-based self-attention for length-invariant sentiment aggregation, negation gating through W_V/ReLU/W2, and a tiered movie-review sentiment lexicon in E. |
| 4 | `LLM from θ0` | 2 | `invalid` | 0.5790 → 0.5790 | 0 | Calibrate W2 logits, separate mild grammatical negators from strong privatives with a b1[5] threshold and sharper W_V negation gating, and refine ambiguous/missing lexicon entries in E. |
| 4 | `LLM from θ0` | 3 | `accepted` | 0.5790 → 0.5703 | 89 | Calibrate W2/W_K confidence, add a b1[5] threshold to prevent standalone grammatical negators (not/n't/never/without) from over-penalizing positive reviews while moving privatives to d1, and refine ambiguous lexicon weights in E. |
| 4 | `Num → LLM` | 1 | `accepted` | 0.5369 → 0.4974 | 276 | Shift inverted and under-trained sentiment word embeddings along the learned sentiment axis and calibrate under-confident output logits by scaling W2 and b2 by 1.45. |
| 4 | `Num → LLM` | 2 | `accepted` | 0.4974 → 0.4838 | 55 | Further calibrate output logits by scaling W2 and b2 by 1.25, and strengthen under-trained/inverted negative cues (without, not, barely, hardly, cold, neither, rarely) along the effective sentiment axis. |

---

## 8. Methodological Confounds & Open Caveats

1. **Prompt size scales with parameter count:** Per-round input tokens grew from `6,849` (`logreg`, 514 params) to `28,734–30,564` (`mlp`/`deepmlp`, 4,146–4,418 params) to `40,949` (`attn640`, 5,538 params).
2. **`logreg` convexity (`wd=0`):** With `lr=1e-3` and `G=1,000`, AdamW has not reached its 50k optimum (`dev_ce 0.612` vs `0.585` for `LLM→Num` and `0.579` for `Num→LLM`), so the Rung 1 `LLM→Num` gain reflects both a faster early trajectory and implicit regularization against overfitting the 2,048-sentence pool (`4k` dev acc `0.6716`, `50k` dev acc `0.6654`).
3. **`attn640` changes both architecture and input representation:** Moving from 256 TF-IDF bag-of-words features to 640-word sequential tokens (`L_MAX=24`, ~53% `[UNK]` rate) introduces a representation confound alongside attention.
4. **Within-seed editor variance unmeasured:** Each seed ran one trajectory per condition; differences of `~1–2` points with `n=3` or `n=5` seeds (e.g., Option C `numpy` vs no-tools) should be treated as hints rather than settled gaps.
5. **Exploratory test status:** All non-`main` test evaluations (`pilot`, `ext_tools*`, `ext_scale_*`) are post-freeze exploratory checks.
