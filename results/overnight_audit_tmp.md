# Overnight Audit, Verification & Spend Report

Generated: 2026-12-13 (read-only audit; $0 API spend).

---

## 1. Process & Log Inspection

### 1.1 Running Processes
- `ps aux | grep -E 'run_overnight|run_editing|caffeinate' | grep -v grep` returned **0 running processes**. All overnight jobs have finished.

### 1.2 Logs Inspected
- `logs/overnight.log` (59,319 bytes, 803 lines): `scripts/run_overnight.sh` (PID `9608`) ran sequentially from `2026-12-13T08:09:55Z` to `2026-12-13T13:54:58Z` (~5h 45m total wall clock), exiting with `failures=0` (status `0` on all 6 steps + final `gemini_spend.py` summary).
- `logs/overnight_post_partA.log` (73,088 bytes, 956 lines): full stdout/stderr of Step 6/6 (`.venv/bin/python scripts/analyze_trajectories.py --all`), exited with status `0`.
- Note: `logs/overnight_claude.log` and `logs/overnight_gemini.log` do not exist because `scripts/run_overnight.sh` ran a single sequential Gemini runner (`--max-workers 1`) and did not launch a parallel Claude stream.

### 1.3 Overnight Result Folders & Round Outcomes
All 5 Gemini editing folders completed **105 / 105** expected rounds (`gemini-4-neon`, thinking `medium`, `k_init=3`, `k_post=2`):

| Folder | Arch | Phase / Seeds | Tools | Expected / Completed | Accepted | Rejected | Invalid | Retries / Waits | Step Wall |
|---|---|---|---|---|---|---|---|---|---|
| `results/pilot_gemini-4-neon/` | `mlp` | `pilot` (100–102) | `None` | 15 / 15 | 13 | 2 | 0 | 0 | 1,431 s |
| `results/ext_tools_numpy_gemini-4-neon/` | `mlp` | `pilot` (100–102) | `numpy` (cap 8) | 15 / 15 | 13 | 2 | 0 | 0 | 2,653 s |
| `results/ext_scale_logreg_gemini-4-neon/` | `logreg` | `main` (0–4) | `None` | 25 / 25 | 25 | 0 | 0 | 0 | 1,758 s |
| `results/ext_scale_deepmlp_gemini-4-neon/` | `deepmlp` | `main` (0–4) | `None` | 25 / 25 | 23 | 2 | 0 | 1 (`attempts=2`) | 2,607 s |
| `results/ext_scale_attn640_gemini-4-neon/` | `attn640` | `main` (0–4) | `None` | 25 / 25 | 22 | 2 | 1 | 73 HTTP 429 waits | 11,723 s |
| **Total (5 Gemini folders)** | — | **21 seed-runs (42 trajs)** | — | **105 / 105** | **96** | **8** | **1** | **73 waits + 1 retry** | **~20,172 s** |

#### Other Overnight / Prep Folders under `results/`
- `results/ext_scale_logreg/` and `results/ext_scale_deepmlp/`: contain only `adamw_sweep.json` (the free CPU AdamW LR sweep from prep; 0 Claude editing trajectories were run, and `analyze_trajectories.py --all` skipped them with `[warn] no completed seeds ..., skipping`).
- `results/ext_trajectories/`: updated cleanly by Step 6/6 (`summary.json`, `tables.md`, `traj_alignment.png`, `traj_norms_rank_survival.png`, `budget_four_axes.png`, `mcnemar_test.png`, `pareto_cross_runs.png`).

#### Exact Invalid Patch & Retry Details
- **Invalid round (1/105):** `results/ext_scale_attn640_gemini-4-neon/seed4/llm_from_init/round02.json`
  - `outcome`: `"invalid"` (`ce_before`: `0.579023`, `ce_after`: `0.579023`, `n_params_changed`: `0`, `n_ops`: `23`)
  - Exact `error`: `"Invalid patch: op 2: value shape (2,) does not match selection (2, 1)."`
- **Non-429 retry (1/105):** `results/ext_scale_deepmlp_gemini-4-neon/seed3/llm_from_init/round02.json`
  - `attempts`: `2` (no log line printed in `overnight.log`, consistent with a transient non-429/503 error caught before `usageMetadata` was returned; attempt 2 hit the prompt cache for `28,514 / 30,571` input tokens = `93.27%`, lowering round cost to `$0.2020`).
- **HTTP 429 rate-limit waits (73 in `logs/overnight.log`, all during Step 5 `attn640`):**
  - Every wait slept `60 s` without consuming an attempt or a round (`73 × 60 s = 4,380 s` of sleep, accounting for the bulk of the difference between `attn640` step wall `11,723 s` and sum of successful-attempt `wall_s` `2,995.9 s`).
  - Breakdown of HTTP 429 messages:
    - `67`: `"Your project has exceeded its monthly spending cap. Please go to AI Studio at https://ai.studio/spend to manage your project spend"`
    - `6`: `"Your project is temporarily rate-limited to prevent exceeding its monthly spending cap. Please raise your project spend cap or wait"`

---

## 2. Gemini Spend & Token Audit

`.venv/bin/python scripts/gemini_spend.py results/` reports **42 trajectories, 105 rounds, grand total = \$36.9361** (all `gemini-4-neon`, thinking `medium`, all `basis = recorded`).

Note on accounting in `src/editor.py`: `usage` and `wall_s` record only the final successful attempt of a round, whereas `cost_usd` sums all API responses in that round (including failed attempts). Note also that `output_tokens` already includes `thinking_tokens` (`candidatesTokenCount + thoughtsTokenCount`), and `input_tokens` (`promptTokenCount`) includes `cache_read_input_tokens` (`cachedContentTokenCount`), so `uncached_input = input_tokens - cache_read_input_tokens` and `non_thinking_output = output_tokens - thinking_tokens`.

### 2.1 Per-Folder Totals and Per-Round Mean ± SD

| Metric (per round unless noted) | `pilot_gemini-4-neon` (n=15) | `ext_tools_numpy_gemini-4-neon` (n=15) | `ext_scale_logreg_gemini-4-neon` (n=25) | `ext_scale_deepmlp_gemini-4-neon` (n=25) | `ext_scale_attn640_gemini-4-neon` (n=25) | **All Gemini (n=105)** |
|---|---|---|---|---|---|---|
| **Input total** (`promptTokenCount`) | 28,733.8 ± 93.7 | 381,923.6 ± 69,624.6 | 6,849.0 ± 82.8 | 30,564.1 ± 116.5 | 40,949.2 ± 258.1 | **77,323.0 ± 128,111.5** (sum 8,118,917) |
| **Input uncached** | 28,733.8 ± 93.7 | 60,714.3 ± 4,746.1 | 6,849.0 ± 82.8 | 29,423.5 ± 5,702.5 | 40,949.2 ± 258.1 | **31,164.4 ± 17,413.1** (sum 3,272,263) |
| **Input cached** (`cachedContentTokenCount`) | 0.0 ± 0.0 | 321,209.3 ± 67,341.3 | 0.0 ± 0.0 | 1,140.6 ± 5,702.8 | 0.0 ± 0.0 | **46,158.6 ± 115,534.6** (sum 4,846,654) |
| **Cached input %** | 0.00% ± 0.00% | 83.56% ± 3.49% | 0.00% ± 0.00% | 3.73% ± 18.65% | 0.00% ± 0.00% | **12.83% ± 30.44%** |
| **Output + thinking** (`output_tokens`) | 15,345.1 ± 3,382.0 | 24,144.5 ± 6,317.1 | 11,429.0 ± 2,027.1 | 15,608.3 ± 3,734.3 | 19,648.6 ± 4,424.0 | **16,757.0 ± 5,736.2** (sum 1,759,490) |
| **Thinking tokens** (`thinking_tokens`) | 13,471.3 ± 3,054.3 | 13,906.2 ± 3,470.8 | 9,633.4 ± 2,304.0 | 13,971.7 ± 3,473.4 | 17,566.6 ± 3,951.1 | **13,713.9 ± 4,253.2** (sum 1,439,956) |
| **Output non-thinking** | 1,873.7 ± 757.3 | 10,238.3 ± 4,328.0 | 1,795.6 ± 738.0 | 1,636.6 ± 558.0 | 2,082.0 ± 808.7 | **3,043.2 ± 3,418.1** (sum 319,534) |
| **Wall time (s)** | 95.37 ± 20.35 | 176.87 ± 33.13 | 70.32 ± 11.18 | 99.15 ± 25.39 | 119.84 ± 25.06 | **107.77 ± 40.34** (sum 11,316.3 s) |
| **Cost per round (USD)** | \$0.3164 ± 0.0506 | \$0.5925 ± 0.1051 | \$0.1920 ± 0.0303 | \$0.3226 ± 0.0605 | \$0.4176 ± 0.0662 | **\$0.3518 ± 0.1408** |
| **Folder total USD** | **\$4.7457** | **\$8.8874** | **\$4.7995** | **\$8.0641** | **\$10.4394** | **\$36.9361** |
| **Folder total round wall (s)** | 1,430.6 s | 2,653.1 s | 1,758.0 s | 2,478.6 s | 2,995.9 s | **11,316.3 s** |

### 2.2 Per-Folder Min / Max Ranges (Per Round)
- `pilot_gemini-4-neon`: input `28,598–28,904`, output+think `10,679–22,198` (think `9,993–20,505`), wall `67.17–141.09 s`, cost `\$0.2463–\$0.4188`.
- `ext_tools_numpy_gemini-4-neon`: input `216,760–489,734` (uncached `52,128–71,316`, cached `160,381–418,418`, cache `73.99%–86.38%`), output+think `12,957–34,102` (think `8,001–21,857`), wall `117.87–232.64 s`, cost `\$0.4001–\$0.7563`.
- `ext_scale_logreg_gemini-4-neon`: input `6,713–7,009`, output+think `7,159–15,649` (think `4,914–14,528`), wall `45.96–95.39 s`, cost `\$0.1284–\$0.2550`.
- `ext_scale_deepmlp_gemini-4-neon`: input `30,368–30,768` (uncached `2,057–30,768`, cached `0–28,514`, cache `0%–93.27%`), output+think `9,729–23,978` (think `8,708–22,027`), wall `60.90–168.41 s`, cost `\$0.2020–\$0.4508`.
- `ext_scale_attn640_gemini-4-neon`: input `40,404–41,339`, output+think `13,798–29,057` (think `12,281–25,092`), wall `85.05–175.37 s`, cost `\$0.3310–\$0.5597`.

*(No Claude overnight editing trajectories were run; `results/ext_scale_logreg/` and `results/ext_scale_deepmlp/` contain only `adamw_sweep.json`.)*

---

## 3. Trajectory Verification & Determinism Check

### 3.1 Supporting Verifier (`scripts/verify_gemini_runs.py`)
Left the parked `gemini/verification/verify_gemini.py` untouched and added `scripts/verify_gemini_runs.py`, which supports `mlp`, `logreg`, `deepmlp`, and `attn640` (including batch token-row ops `"tokens"` on `E`). For every finished Gemini trajectory, it verifies:
- `theta0.npz == init_params(seed, arch)` and `num_only.npz` matches deterministic `train_adamw(...)` replay;
- `round00_params.npz` equals the start checkpoint;
- every round's regenerated `build_prompt(...)` matches `roundNN_prompt.txt` byte-for-byte and matches `prompt_sha256`;
- `extract_patch(response)` matches `roundNN_patch.json` (or raises the exact recorded `PatchError` on invalid rounds without mutating weights);
- `apply_patch(...)` + `evaluate(...)` reproduces `ce_before`, `ce_candidate`, `ce_after`, accept/reject decisions, `n_params_changed`, `summary`, and `roundNN_params.npz` identically (`np.array_equal`);
- for `numpy` rounds, `roundNN_toolstate.npz` matches current `params`, `X_shown`, and `y_shown`.

### 3.2 Verification Results (`.venv/bin/python scripts/verify_gemini_runs.py`)
All **5 folders / 42 trajectories / 105 rounds** passed with **0 failures**:
- `[PASS] ext_scale_attn640_gemini-4-neon` (`arch=attn640`, seeds `0..4`, 10 trajs, 25 rounds: `22 acc / 2 rej / 1 inv`, `max_ce_err=0.00e+00`, `max_adamw_diff=0.00e+00`; batch `tokens` ops exercised in `22/24` valid patches, `393` ops total)
- `[PASS] ext_scale_deepmlp_gemini-4-neon` (`arch=deepmlp`, seeds `0..4`, 10 trajs, 25 rounds: `23 acc / 2 rej / 0 inv`, `max_ce_err=0.00e+00`, `max_adamw_diff=0.00e+00`)
- `[PASS] ext_scale_logreg_gemini-4-neon` (`arch=logreg`, seeds `0..4`, 10 trajs, 25 rounds: `25 acc / 0 rej / 0 inv`, `max_ce_err=0.00e+00`, `max_adamw_diff=0.00e+00`)
- `[PASS] ext_tools_numpy_gemini-4-neon` (`arch=mlp`, seeds `100..102`, 6 trajs, 15 rounds: `13 acc / 2 rej / 0 inv`, `max_ce_err=0.00e+00`, `max_adamw_diff=0.00e+00`)
- `[PASS] pilot_gemini-4-neon` (`arch=mlp`, seeds `100..102`, 6 trajs, 15 rounds: `13 acc / 2 rej / 0 inv`, `max_ce_err=0.00e+00`, `max_adamw_diff=0.00e+00`)

### 3.3 `N_G(θ0)` Byte-Identity Check vs `results/pilot/`
Both `theta0.npz` and `num_only.npz` (`N_G(θ0)`) for seeds `100, 101, 102` in `results/pilot_gemini-4-neon/` and `results/ext_tools_numpy_gemini-4-neon/` are **byte-identical** (`read_bytes()` equal, `np.array_equal` True) to `results/pilot/seed{100,101,102}/`:
- `pilot_gemini-4-neon/seed{100,101,102}`: `num_only.npz` bytes_equal = `True, True, True`; `theta0.npz` bytes_equal = `True, True, True`.
- `ext_tools_numpy_gemini-4-neon/seed{100,101,102}`: `num_only.npz` bytes_equal = `True, True, True`; `theta0.npz` bytes_equal = `True, True, True`.

---

## 4. Tool Audit on `results/ext_tools_numpy_gemini-4-neon/`

### 4.1 Tool Calls Per Round & 8-Call Cap Accounting
- **Total logged tool calls:** `119` across `15` rounds (`mean = 7.933 ± 1.668`, `min = 4`, `max = 9`).
- **8-call execution cap mechanics:** In `src/tool_server.py`, `calls += 1` runs *before* `elif calls > MAX_CALLS`, so the 8th call executes (`calls=8`), and any attempted 9th call is logged as `calls=9` with `is_error=True` and `"tool budget exhausted (8 calls this round); write your patch now."`.
- **Cap hits:** **11 / 15 rounds** reached the 8-call execution cap:
  - **9 rounds** executed 8 calls and then had a 9th call refused (`calls=9`, `num_turns=10`).
  - **2 rounds** (`seed101/llm_from_init/round02` and `seed102/llm_from_init/round03`) executed 8 calls and submitted their patch without attempting a 9th (`calls=8`, `num_turns=9`).
  - **4 rounds** used fewer than 8 calls (`4, 5, 6, 7` calls).
- **Tool errors (`26 / 119` logged calls):**
  - `9`: `tool budget exhausted (8 calls this round)` (9th call refused)
  - `7`: `rejected by sandbox: import of 'json' not allowed (only numpy, math)`
  - `4`: `NameError: name 'exec' is not defined` (caused by `np.random.default_rng` triggering an internal submodule import blocked by `delattr(builtins, 'exec')` in `PRELUDE`)
  - `6`: stateless-process `NameError`s (`forward` ×3, `zero_feats` ×1, `p1` ×1, `ld` ×1)

### 4.2 Private Sandbox Forward Passes (`roundNN_toolcalls.jsonl`)
- Using `estimate_sandbox_forward_examples` in `scripts/analyze_trajectories.py` (which matches `results/ext_trajectories/summary.json` identically):
  - **How it counts:** skips `"rejected by sandbox"` calls; parses each call's AST for helper functions that reference `X_shown` (or matrix ops on an input) and counts calls to those helpers on `X_shown` (even if a later line like `import json` or `NameError` failed, or at top level when `not is_error` via `X_shown @` / `@ X_shown` / `zip(...X_shown)`), multiplying each evaluation pass by `n_shown = 16`.
  - **Total sandbox forward-example equivalents:** **`1,152`** across 15 rounds (`mean = 76.80` examples/round = `4.8` shown-batch passes/round; `min = 32` [2 passes], `max = 128` [8 passes]).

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

### 4.3 `AUDIT_RE` Inspection & Manual Code Review
- `AUDIT_RE` matched **31 / 119** tool calls. Every single matched call (plus an expanded regex scan over the remaining 88 calls for `optimize|minimize|gradient|descent|lstsq|pinv|fit|search|sweep|grid|for ... in [...]|best`) was manually inspected.
- **Verdict: 0 violations** (no parameter-vector gradient descent $\nabla_\theta \mathcal{L}$, no least squares/pseudoinverse fitting, no automated multi-patch search over weights).
- **Breakdown of the 31 `AUDIT_RE` matches:**
  1. **27 calls — Feature / hidden-unit inspection & hand-written patch construction/verification** (`for i/j/u/k/rank in range(...)` over the 256 features, 16 hidden units, or 16 shown examples):
     - Listing/sorting positive, negative, and zero-weight features in `W1` (`seed100/llm_from_init/round02#2,#3`; `seed101/llm_from_init/round03#3`; `seed102/llm_from_init/round02#2,#4`; `seed102/llm_from_init/round03#1,#5`).
     - Computing single-feature `logit_diff(e_j)` across all 256 features on `num_only` / `llm_after_num` weights (`seed100/llm_after_num/round01#1..4,#02#4,#5`; `seed101/llm_after_num/round01#7`; `seed102/llm_after_num/round01#2,#3,#6,#7`).
     - Converting a hand-authored `pos_updates` / `neg_updates` lexical dictionary into compact JSON `ops` lists, syncing saturation/negation gates, and checking `X_shown` CE (`seed100/llm_from_init/round02#5,#6`; `seed101/llm_from_init/round02#7,#8`; `seed102/llm_from_init/round02#5..9` — where `#5`, `#7`, `#8` failed on `import json` and `#9` hit the 8-call cap).
  2. **1 call — Synthetic rank-1 SVD comparison** (`seed102/llm_after_num/round01#4`, matched `for i in range(1000)`):
     - Generated 1,000 random 1–6 feature vectors to compare `W1` vs its rank-1 SVD approximation (`W1_rank1`). Failed at line 41 with `NameError: name 'exec' is not defined` on `np.random.default_rng(0)`.
  3. **3 calls — Analytical 1D scalar logit-scale derivative `dCE/ds` or `dCE/d(alpha)`** (matched `'grad'`):
     - `seed100/llm_from_init/round03#4` (`is_error=False`): Computes scalar derivative $\sum_i d\text{CE}_i/ds$ of CE w.r.t. a single global logit multiplier $s$ on the 16 `X_shown` errors (`+6.765`), paired with manual assumptions for the 21 unseen errors and 79 unseen correct examples, to check the sign of rescaling logits.
     - `seed102/llm_from_init/round03#3` (`is_error=True`, `NameError: p1`) and `#4` (`is_error=False`): Same 1D scalar logit-scale derivative $d(\sum \text{CE})/d\alpha$ on `X_shown` (`+9.976`) plus manual estimates for the 26 unseen errors and 86 unseen correct examples.
  - *(Note from extra non-`AUDIT_RE` scan)*: In those same late rounds (`seed100/llm_from_init/round03#6`, `seed101/llm_from_init/round03#6..8`, `seed102/llm_after_num/round02#7,#8`), Gemini also ran 1D sensitivity tables over ~6–9 scalar logit-multiplier values (`scale in [1.0..1.7]` or `alpha in [0.95..1.40]`) on reconstructed synthetic 128-example logit distributions calibrated to match the prompt's reported overall CE, and in `seed102/llm_after_num/round02#9` (blocked by the 8-call cap) tested 4 SVD tail-shrinkage values (`[1.0, 0.7, 0.5, 0.0]`) on `X_shown`. All remain single-scalar diagnostic checks of hand-designed edits rather than parameter-vector optimization or automated weight search.
