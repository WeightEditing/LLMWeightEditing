# Lab notebook

Chronological record of what was done, decisions made, and deviations from the proposal.

## 2026-12-07/08 — Setup

**Dataset retrieval.** The proposal requires the original SST [Socher et al. 2013] with the original
train/dev/test boundaries and complete sentences (root labels). `nlp.stanford.edu` could not be reached
from this machine (connection refused on ports 80/443). Instead, the Hugging Face auto-converted
parquet of `stanfordnlp/sst` (the official loader for the Stanford release) was used:
- `ptb` config = `trainDevTestTrees_PTB.zip` (one PTB tree per sentence, root label = 5-class
  sentence label). Split sizes match the original: 8,544 / 1,101 / 2,210.
- `default` config (sentence-level float scores, parse-tree parent pointers) was also downloaded
  for provenance but is not used.
- SHA-256 of the files are in the first commit message context. After binarization (drop root label 2):
  train 6,920, dev 872, test 1,821, the standard SST-2 sentence-level sizes, which confirms the
  splits are right.

**Preprocessing (`src/data.py`).** Leaves of the PTB tree are joined into the sentence (PTB bracket
escapes undone). Labels 0–1 → negative, 3–4 → positive. A stratified pool of 2,048 training
sentences was drawn with data seed 0 (980 neg / 1,068 pos). The feedback subset is 128 stratified
sentences of the pool (61/67); it remains in the pool, so numerical methods train on it too.
Features: lower-cased tokens, punctuation dropped, English stop words removed **except negation
words** (not, n't, no, never, nothing, nor, neither, none, nobody, nowhere, without, hardly, barely).
Unigrams and bigrams were ranked by pool document frequency and the top 256 kept. Negation words
with pool df ≥ 2 were forced in, which added 7. TF-IDF with IDF fitted on the pool only, L2-normalised.
The result is 248 unigrams and 8 bigrams. 9% of pool sentences and 7% of dev sentences have no
active feature (an inherent limitation of a 256-feature bag of words).
*Interpretation choice:* the proposal says "retaining negation words"; this was read as "stop-word
removal that keeps negations". Test features live in a separate file loaded only with `include_test=True`.

**Target.** 256→16→2 MLP, ReLU, PyTorch default init per seed; 4,146 parameters (asserted).

**Editor (deviation).** The proposal names "GPT-6 Astra". At the user's instruction the editor is
**Claude Opus 5.5 (`claude-opus-5-5`), effort `high`**, called through the headless Claude Code CLI
(`claude -p`, v2.1.339) with **all tools disabled** (`--tools ""`, `--strict-mcp-config`), a custom
system prompt, an empty working directory and no session persistence. The editor therefore cannot
run code, compute gradients or see any data beyond the prompt. No API key was available, so the
CLI was the access path. Model id, effort, token usage, cost and wall time are logged per call.

**Editor interface (`src/editor.py`).** Each round the prompt contains the task, the input
representation, the architecture, the protocol/acceptance rule, the patch grammar, a summary of
this trajectory's own previous rounds (outcome, CE, the editor's own one-line summary), the
feedback CE and accuracy, **every tensor value** (3 decimals; W1 listed per feature with its name),
and up to 16 misclassified feedback sentences (highest loss first) with their active features.
The patch is a JSON list of set/add/scale ops on index/name selections of W1, b1, W2, b2. One
patch and one candidate evaluation per round. The patch is kept iff feedback CE strictly decreases.
Invalid or rejected patches consume the round. CLI/network failures are retried and do not consume
a round. Usage-limit errors wait for the limit reset. Every prompt, raw response, parsed patch,
outcome and per-round checkpoint is saved under `results/<phase>/seed<s>/<trajectory>/`.

**Smoke test** (seed 999, not reported): one round from random init gave feedback CE 0.699→0.609
and dev acc 0.491→0.642. The editor zeroed two hidden units and rewrote them as positive and
negative sentiment-lexicon detectors.

## Pilot (dev only; seeds 100–102)

**AdamW grid** (`results/pilot/adamw_sweep.json`): lr ∈ {3e-4, 1e-3, 3e-3} × wd ∈ {0, 0.01}, 4,000
steps logged. Dev accuracy plateaus at ≈0.67 for every config by 300–1,000 steps. Dev CE rises
afterwards (overfitting), faster for larger lr. **G = 1,000** is past the accuracy plateau for
every config, so G was fixed at 1,000. All six configs are within 0.005 dev acc at G=1,000 →
tie broken by lowest dev CE → **lr = 3e-4**. wd 0 and 0.01 are identical to 4 d.p. → **wd = 0.01**.

**Perturbation scale** (`results/pilot/sigma_sweep.json`): from N_G(θ0), 10 candidates of
Gaussian noise on 1% of coordinates (41 params), same acceptance rule. σ ∈ {0.01 … 1.0}: best
dev acc at σ = 1.0, the grid edge, so the grid was extended to 3.0 and 1.0 remained best.
**σ = 1.0.** Every σ changes dev acc by < 0.4 points, so the control is weak at any scale.

**Editor pilot** (3 seeds × 2 trajectories × K=5 = 30 rounds; $7.0; ≈2 min wall in parallel):
- 28 accepted, 2 rejected, 0 invalid patches.
- LLM only (T_5(θ0)) dev acc 0.633 ± 0.010 vs numerical only 0.672 ± 0.002. Nearly all of
  the gain comes in round 1 (lexicon units); later rounds are small, targeted fixes.
- Num→LLM: on the feedback set the repair is very clean (net +12, +5, +6 examples, 0–1
  introduced), but on dev corrected ≈ introduced (net +5, +1, −3 of 872). Mean dev +0.001.
- LLM→Num: equal to numerical-only at G=1,000 (+0.0015), but much faster early: dev acc at step
  100 is 0.639 vs 0.491 (numerical-only stays on the majority class until about step 150 at lr 3e-4).
- Δ (pilot) = −0.0004, seeds [+0.015, +0.007, −0.023].
- LR continuations: at 0.1× and 0.01× lr the LLM-written classifier is almost fully preserved
  (96–100% of its correct dev examples stay correct), but it barely adapts. Random-start
  training at those rates stays near chance in 1,000 steps.
- Matched wall-clock continued AdamW: the editing wall time (≈2 min) would allow ≈1.6M AdamW
  steps. The pre-set cap of 50,000 steps was binding and already overfits strongly (dev CE 1.46,
  acc 0.653). The cap is kept (documented deviation: "matched wall-clock, capped at 50k steps").

**Protocol decisions after the pilot:** no changes to prompt, interface or hyperparameters. The
protocol was frozen in `protocol.json` before any test-set access. Main study: seeds 0–4, K=10.

## Main study (seeds 0–4, K=10)
- Launched 2026-12-08 03:25 EST, 10 trajectories in parallel.
- New failure mode not seen in the pilot: some round-1 patches were **invalid** because they named
  words that are not among the 256 features (e.g. 'wonderful', 'portrait'). Per the frozen protocol
  these rounds count, and the error is shown to the editor in the next round.
- At about 65/100 rounds the Claude usage limit was hit (resets 08:10 EST). The runner waits and
  retries every 15 min (up to 6 h). Trajectories are resumable: re-running
  `scripts/run_editing.py main` continues from the last saved round without repeating any.
- 08:11 EST: limit reset. The sleeping runner was stopped and restarted. It resumed from the saved
  rounds (no round repeated) and finished the remaining rounds (`logs/main_editing_part{1,2}.log`).
  Rounds that were in flight when the limit hit had not been saved, so they were simply issued
  again after the reset. The limit errors never reached the editor or consumed a round.
- Totals: 100 rounds, 94 accepted, 4 rejected, 2 invalid (both out-of-vocabulary feature names in
  round 1 of LLM-only trajectories). Editor cost $22.93.
- Analysis with test (`scripts/analyze.py main --test`), run once after all rounds finished;
  `scripts/report.py main` → `results/main/tables.md`, `figures/main_*.png`, `REPORT.md`.
- Matched wall-clock AdamW control hit the 50k-step cap in 5/5 seeds (budget ≈181 s ≈ 2.4M steps).
- Not run: optional extensions (masked feature names, 256-sentence condition).

## 2026-12-12/13: Tool-use extension (exploratory)
- The user asked how the editor behaves with (A) a calculator and (B) numpy + math only. I ran it
  on the pilot seeds at K = 5, so it is directly comparable to the no-tools pilot. The frozen
  main study and `protocol.json` are unchanged. The no-tools prompt was verified to be
  byte-identical after the refactor.
- Tools are served by a custom MCP stdio server (`src/tool_server.py`), passed to
  `claude -p` with `--mcp-config`, `--strict-mcp-config`, `--tools ""` (no built-in tools) and
  `--allowedTools mcp__ed__<tool>`. The CLI version was now 2.1.346.
- The numpy sandbox runs `python -I` in an empty working directory with a 20 s limit. Imports are
  limited to numpy and math by an AST check plus a runtime import guard. File, eval, exec and
  dunder access are blocked. Preloaded: the current weights and the shown errors only. Cap of 30
  calls per round. Every call is logged to `roundNN_toolcalls.jsonl`.
- One-round smoke tests of both modes ran in the scratch directory and were not kept. N_G(θ0) was
  byte-identical to the pilot's.
- Results: 60 rounds, all accepted, $17.62. 3 flagged numpy calls were inspected and judged
  benign (per-feature polarity scans). See the REPORT section "Extension: giving the editor a tool".
- 2026-12-13: Calculator + dot(): new mode `calcdot`. The old `calc` is unchanged and still rejects
  dot(). Same seeds and K. 30 rounds, $7.73. 23 tool calls (0.8 per round), 20 of them used dot(),
  0 errors. All differences from the other editors are within noise (see `results/ext_tools/tables.md`).

## 2026-12-13: Attention extension, step 1 (training only, dev only, no editor)
- Model (`src/attn_model.py`): token sequence (same tokenizer, unknown words → [UNK], max 24
  tokens) → word + position embeddings → one attention head with a residual connection → mean
  pool → ReLU(+b1) → W2. With the attention path removed it becomes "mean of word vectors →
  ReLU → W2", the same shape as the bag-of-words MLP.
- 248 feature words at D=16: 5,186 params. 67% of pool tokens are [UNK].
  640 words at D=8: 5,538 params. 53% [UNK].
- Pilot (`scripts/pilot_attn.py`; seeds 100–102; lr × wd grid; 4,000 steps; logs
  `logs/pilot_attn_v*.log`). Best dev accuracy:

  | Setup | best dev accuracy |
  |---|---|
  | MLP | 0.672 |
  | 248/D16, attention | 0.670 |
  | 248/D16, no attention | 0.674 |
  | 640/D8, attention | 0.694 |
  | 640/D8, no attention | 0.695 |

  On dev sentences containing a negation (n=200), accuracy at step 4,000 is 0.61–0.65 for every
  model.
- Conclusion: a larger vocabulary helps by about 2 points. Gradient training on 2,048 sentences
  does NOT learn useful attention: it matches the no-attention model and overfits sooner.

## 2026-12-13: Option A — Trajectory, Alignment, Four-Axis Budget & McNemar Analysis ($0, zero API calls)
- **Doc & protocol clarifications (`REPORT.md`):**
  - Toned down the headline from "Order matters, and in one direction" to lead with the early-learning
    head start (`0.650` vs `0.528` dev at step 100) and frame the ~1-point final test gap (`0.6624` vs
    `0.6521`) as small relative to editor variance, though consistent across 5/5 seeds.
  - Documented that running the main study with tools disabled (`--tools ""`) was our interpretation
    of the proposal's *recorded* tool-configuration requirement alongside its ban on gradients,
    optimizer calls, and extra candidate evaluations.
  - Synced `REPORT.md` exploratory sections with `calcdot` (`results/ext_tools/tables.md`) and
    attention step-1 (`results/ext_attention/`, `logs/pilot_attn_v*.log`).
- **Trajectory & budget script (`scripts/analyze_trajectories.py`, outputs in `results/ext_trajectories/`):**
  - Supports `--targets` and `--all` auto-discovery (`results/main/`, `results/pilot/`, `results/pilot_*/`,
    `results/ext_tools_*/`, `results/ext_scale_*/`) without crashing on missing or partial folders;
    handles `mlp`, `logreg`, `deepmlp`, and `attn640`, plus matched-`K` `Delta_s` (`min(K_init, K_post)`).
  - Executed on `results/main/seed{0..4}/` (`K=10`, `G=1,000`, `lr=3e-4`, `wd=0.01`, `batch=64`):
    1. **Deterministic AdamW replay:** Replayed `N_G(theta0)` and `N_G(T_K(theta0))` with snapshots at
       `[0, 1, 5, 10, 25, 50, 100, 200, 300, 400, 600, 1000]`. Verified `max_abs_diff = 0.00e+00`
       against saved `num_only.npz` in 5/5 seeds.
    2. **Direction alignment (`cos(Delta_theta_k, -grad L(theta_{k-1}))`):** Accepted rounds align weakly
       with `-grad L_fb` (`0.078 ± 0.048` full / `0.171 ± 0.101` `W1` for `LLM only`; `0.099 ± 0.051` /
       `0.116 ± 0.061` for `Num → LLM`), and ~0 or negative with `-grad L_pool` (`0.004` / `-0.028`) and
       `-grad L_dev` (`-0.005` / `0.008`), turning negative on dev in `LLM only` rounds 5–10 (`-0.031` full
       / `-0.102` `W1` at round 6). Cumulative `cos(T_K(theta0)-theta0, N_G(theta0)-theta0) = 0.080 ± 0.079`.
    3. **Magnitude, sparsity & effective rank:** `LLM only` cumulative `||Delta_theta||_2 = 14.33 ± 2.86`,
       `12.67%` params changed, effective rank `1.96 ± 0.04`; `Num only` `5.38 ± 0.13`, `100.0%` changed,
       rank `1.48 ± 0.04`.
    4. **Lexicon-unit survival (`LLM → Num`):** Top-2 LLM hidden units (mean `W1` norm `9.969` vs `0.575`
       for remaining 14) retain `0.9960 ± 0.0018` `W1` cosine (`1.005` norm ratio, `0.9992` `W2` cosine)
       after AdamW, while the remaining 14 units adapt (`0.4492 ± 0.0226` `W1` cosine, `2.201×` norm growth).
    5. **Four-axis budgets & early-stopped AdamW control:** Computed iso-round `K=1,2,3,10` and iso-cost
       `$0.50/$1.00` slices (`K=2` `LLM → Num` reaches `0.6684` test, `Delta_s = -0.0130`; `K=3` `0.6677`,
       `Delta_s = -0.0131`). Within the ~181 s wall-clock budget (≤50k steps), dev-CE early-stopped AdamW
       picks step `1,080` (`0.08 s` from `theta0`, `0.6516 ± 0.0032` test) and step `130` (`0.01 s` from
       `N_G(theta0)`, `0.6514 ± 0.0015` test), vs unstopped 50k cap (`0.6266` test). Also verified `--all`
       mode parses private `numpy` sandbox forward passes from `roundNN_toolcalls.jsonl` (tested cleanly
       on `main` + `pilot` + `ext_tools_*` into `/tmp/`).
    6. **Paired McNemar test (`LLM → Num` vs `Num only`, n=1,821 test sentences):** Per-seed `(b, c)`:
       `(49, 72)`, `(62, 81)`, `(72, 89)`, `(57, 65)`, `(64, 89)`; pooled `b = 304, c = 396` (net `+92`,
       exact `p = 5.733e-4`, continuity-corrected `chi2 p = 5.828e-4`); unique-sentence sign test
       `156` better vs `127` worse (`1,538` tied, `p = 0.09585`).
- **Gemini backend note:** `src/editor.py` (`GEMINI_PRICES`, `cost_usd`) and `scripts/gemini_spend.py`
  were committed cleanly (`35ce99e`) prior to Option A work; zero paid API calls were run in Option A.

## 2026-12-13: Option B Code Prep, Free AdamW LR Pilots & $0 Local Unit Tests
- **Multi-architecture support (`src/model.py`, `src/attn_model.py`, `src/editor.py`, `src/tool_server.py`, `scripts/run_editing.py`, `scripts/analyze_trajectories.py`):**
  - Added `logreg` (`256→2`, `W1, b1`, 514 params), `deepmlp` (`256→16→16→2`, ReLU, `W1, b1, W2, b2, W3, b3`, 4,418 params), and `attn640` (640-word vocab + `[UNK]`, `D=8`, `L_MAX=24`, `E, pos_emb, W_Q, W_K, W_V, b1, W2, b2`, 5,538 params) alongside the unchanged `mlp` (`256→16→2`, 4,146 params).
  - Added `--arch {mlp,logreg,deepmlp,attn640}`, `--k-init`, `--k-post`, `--max-tool-calls` (default 30), `--lr`/`--wd`/`--G` overrides, `--seeds`, `--max-workers`, and `config.json` metadata output in `scripts/run_editing.py` (`results/ext_scale_<arch>[_<model>]/` for non-MLP rungs; existing folder names preserved for `mlp`).
  - Added per-arch prompt blocks and tensor printing in `src/editor.py`, including labeled `E` rows + `pos_emb`/`W_Q`/`W_K`/`W_V`/`b1`/`W2`/`b2`, sequence-tokenized error formatting, semantic-dim guidance at `θ0`, and batch token-row ops (`{"op": ..., "tensor": "E", "tokens": [...], "dim": ..., "value": ...}`) for `attn640`.
- **Free AdamW LR sweeps (dev only, seeds 100–102, `G=1000`, batch 64; $0):**
  Selection rule: highest mean dev accuracy at `G=1000`, breaking ties within 0.005 by lowest dev CE (then standard `wd=0.01`).
  - **`logreg`** (`results/ext_scale_logreg/adamw_sweep.json`, grid `lr ∈ {3e-4, 1e-3, 3e-3, 1e-2} × wd ∈ {0, 0.01}`):
    - `lr=3e-4` under-converged at `G=1000` (`0.6552 / CE 0.6563`); `lr=3e-3` (`0.6628/0.5911`) and `1e-2` (`0.6693/0.6222`) scored lower acc.
    - Chosen: **`lr=1e-3, wd=0.0, G=1000`** (mean dev acc `0.6762`, dev CE `0.6122`; `wd=0.01` identical acc `0.6762`, CE `0.6124`).
  - **`deepmlp`** (`results/ext_scale_deepmlp/adamw_sweep.json`, same grid):
    - `lr ≥ 1e-3` overfit dev CE by `G=1000` (`CE 0.714–1.801`).
    - Chosen: **`lr=3e-4, wd=0.01, G=1000`** (mean dev acc `0.6728`, lowest dev CE `0.6094`; `wd=0.0` was `0.6774 / CE 0.6095`, within 0.0046 acc tieband).
  - **`attn640`** (verified from `results/ext_attention/pilot_training_v640_d8.json` and `logs/pilot_attn_v640_d8.log`):
    - At `G=1000`, `lr=1e-3` already overfits CE (`1.0014 / acc 0.6774`, vs peak `0.6938` at step 500) and `lr=3e-3` hits `CE 1.784 / acc 0.656`.
    - Chosen: **`lr=3e-4, wd=0.0, G=1000`** (mean dev acc `0.6873`, dev CE `0.5968`; `wd=0.01` is `0.6862 / CE 0.5970`).
  - Updated `ARCH_HPARAMS` in `src/model.py` and the fallback in `scripts/analyze_trajectories.py` (`load_adamw_hparams`).
- **Local $0 mocked unit tests (`tests/test_option_b.py`):**
  - Verified byte-identical `mlp` `theta0`/`num_only` checkpoints and byte-identical `mlp` no-tools prompts (round 1 & round 2 vs `results/pilot/seed100/llm_from_init/`).
  - Verified mocked `run_trajectory` (`K=1 -> K=2` resume), strict-decrease acceptance, batch `tokens` ops on `E`, `--max-tool-calls` enforcement in `src/tool_server.py`, `run_editing.py` CLI `config.json`, and `analyze_trajectories.py` replay (`max_abs_diff = 0.00e+00`) across `logreg`, `deepmlp`, and `attn640` in `/tmp/` with zero API calls and zero artifacts left in `results/`.

## 2026-12-13: Overnight Runner Launch Plan (Option B + Option C on Gemini)
- **Runner (`scripts/run_overnight.sh`):** Idempotent sequential runner (`--max-workers 1`, `set -uo pipefail`, `caffeinate -i` detached session logging to `logs/overnight.log`) executing 5 Gemini editing jobs (105 total rounds) followed by `scripts/analyze_trajectories.py --all` (`logs/overnight_post_partA.log`) and `scripts/gemini_spend.py results/`:
  1. **Option C pilot (no tools):** `pilot --arch mlp --k-init 3 --k-post 2` → `results/pilot_gemini-4-neon/` (15 rounds).
  2. **Option C pilot (`numpy`):** `pilot --arch mlp --tools numpy --max-tool-calls 8 --k-init 3 --k-post 2` → `results/ext_tools_numpy_gemini-4-neon/` (15 rounds).
  3. **Option B Rung 1 (`logreg`):** `main --arch logreg --k-init 3 --k-post 2` → `results/ext_scale_logreg_gemini-4-neon/` (25 rounds).
  4. **Option B Rung 3 (`deepmlp`):** `main --arch deepmlp --k-init 3 --k-post 2` → `results/ext_scale_deepmlp_gemini-4-neon/` (25 rounds).
  5. **Option B Rung 4 (`attn640`):** `main --arch attn640 --k-init 3 --k-post 2` → `results/ext_scale_attn640_gemini-4-neon/` (25 rounds).
  6. **Post-run Part A analysis ($0):** `scripts/analyze_trajectories.py --all > logs/overnight_post_partA.log 2>&1`.
- **Deviations from earlier plan (`OVERNIGHT_PLAN.md`):**
  - Replaced the dual Claude + Gemini stream with sequential execution solely on `gemini-4-neon` (`--editor gemini --editor-model gemini-4-neon --editor-thinking medium --max-workers 1`): all Option B rungs (`logreg`, `deepmlp`, `attn640`) and Option C runs run on Gemini rather than splitting Option B Rungs 1 & 3 onto Claude (`claude -p`).
  - Capped the Gemini `numpy` pilot at `--max-tool-calls 8` (vs default 30) to control input-token growth across turns.

## 2026-12-13: Overnight Gemini-Only Execution, Verification, Tool Audit & `attn640` Forensics
- **Overnight run execution (`scripts/run_overnight.sh`, `logs/overnight.log`):**
  - Executed all 5 Gemini editing steps sequentially (`--editor gemini --editor-model gemini-4-neon --editor-thinking medium --max-workers 1`, `2026-12-13T08:09:55Z` to `13:54:58Z`, ~5h 45m wall clock, `failures=0`), completing **105/105** rounds across 42 trajectories (`k_init=3`, `k_post=2`): **96 accepted, 8 rejected, 1 invalid**.
  - **Override note:** Rungs 1 (`logreg`) and 3 (`deepmlp`) ran on `gemini-4-neon` (`medium`) rather than splitting onto Claude (`claude -p`); `results/ext_scale_logreg/` and `results/ext_scale_deepmlp/` retain only the pre-run CPU `adamw_sweep.json`.
  - **Invalid patch (`1/105`):** `results/ext_scale_attn640_gemini-4-neon/seed4/llm_from_init/round02.json` failed validation (`"Invalid patch: op 2: value shape (2,) does not match selection (2, 1)."`), left weights unchanged, and recovered in `round03`.
  - **Retries & rate-limit waits:** `1` non-429 retry (`ext_scale_deepmlp_gemini-4-neon/seed3/llm_from_init/round02.json`, `attempts=2`, 93.27% cache hit, `$0.2020`); **`73` HTTP 429 waits** (all during `attn640`: `67` monthly-spending-cap + `6` temporary rate-limit messages, each sleeping `60 s` = `4,380 s` total without consuming attempts or rounds, yielding `11,723 s` step wall vs `2,995.9 s` successful-attempt round wall sum).
  - **Spend (`scripts/gemini_spend.py results/`):** Grand total **`$36.9361`** across 105 recorded rounds (`$4.7457` `pilot_gemini-4-neon`, `$8.8874` `ext_tools_numpy_gemini-4-neon`, `$4.7995` `ext_scale_logreg_gemini-4-neon`, `$8.0641` `ext_scale_deepmlp_gemini-4-neon`, `$10.4394` `ext_scale_attn640_gemini-4-neon`; `8,118,917` input tokens incl. `4,846,654` cached, `1,759,490` output+thinking tokens incl. `1,439,956` thinking).
  - **Post-run Option A (`scripts/analyze_trajectories.py --all`, `logs/overnight_post_partA.log`):** Completed cleanly (`exit 0`, `max replay diff = 0.00e+00` across all 10 folders), including early-stopped wall-clock AdamW controls and pooled McNemar tests (`results/ext_trajectories/tables.md`).
- **Post-run verification, script updates & `attn640` forensics ($0 CPU):**
  - **`scripts/verify_gemini_runs.py`:** Verified all 5 Gemini folders (42 trajectories, 105 rounds) with **0 failures** (`max_ce_err = 0.00e+00`, `max_adamw_diff = 0.00e+00`, exact byte-for-byte prompt SHA-256, `extract_patch`/`apply_patch`/checkpoint match incl. `393` batch `tokens` ops on `attn640`, and all `15` `toolstate.npz` files). Confirmed `theta0.npz` and `num_only.npz` for seeds `100–102` in both Gemini pilot folders are byte-identical to `results/pilot/`.
  - **`ext_tools_numpy_gemini-4-neon` audit:** `119` total calls across `15` rounds (`7.933 ± 1.668`/rd); **11/15 rounds** hit the 8-execution cap (`9` refused 9th calls, `2` stopped after call 8; `26/119` errored). Total sandbox forward passes = `1,152` (`76.80`/rd). Manual inspection of all `31/119` `AUDIT_RE`-flagged calls (plus expanded regex scan on the rest) confirmed **0 violations** (feature/unit scans, hand-authored CE checks, 1D scalar logit-multiplier tables).
  - **Analysis script updates:** Added `_<model>` and multi-arch discovery/support to `scripts/analyze.py`, `scripts/analyze_tools.py` (`--all`), `scripts/report.py`, and `src/controls.py`.
  - **`scripts/analyze_attn_forensics.py` (`results/ext_scale_attn640_gemini-4-neon/forensics.{json,md}`):** Discovered `LLM→Num` retains a functional attention circuit (`use_attention=False` drops `dev_neg` by `5.80`/`4.40` pts at `K=2/3`), whereas `Num→LLM` made **0 edits to `pos_emb`, `W_Q`, `W_K`, `W_V`, or `b1`** across all 10 rounds (`5/5` seeds). Consolidated in `results/overnight_digest.md` and `results/overnight_detailed_report.md`.

## 2026-12-13: Four-Suite `$0` CPU Analysis, Final Micro-Checks & Extension Figures
- **Four `$0` CPU suites (`results/zero_dollar_digest.md`):**
  1. **Statistical Baselines & Permutation Control (`scripts/ext_random_baselines.py` → `results/ext_random_baselines/`):** Ran 50 random-init seeds (`1000..1049`) + Best-of-`M` (`M ∈ {5, 10, 50}`) + 5 feature permutations per saved seed (`Perm→Num`). `LLM→Num` sits at the 98th–100th dev percentile (`+1.68` to `+4.76 SD`), beats Best-of-50, and beats `Perm→Num` across all rungs (noting Neon's dense/high-norm rewrites also create a norm anti-prior on `Perm→Num`, whereas Claude's sparse edits isolate semantic alignment cleanly).
  2. **Surgical `attn640` Negation-Circuit Probe (`scripts/ext_attn_circuit_probe.py` → `results/ext_scale_attn640_gemini-4-neon/circuit_probe.{json,md}`):** Added 48 in-vocab minimal pairs (`0 [UNK]`), confound-free `Uniform 1/L` and `pos_emb=0` ablations, `neg→sent` attention-mass tracking (`0.32–0.33` on `dev_neg` vs `0.136` uniform surviving AdamW), plus diagnostics for the Seed-3 `K=2` `W2=27.41` overfitting outlier and the `0.01× lr` exact-zero tie-breaking retention dip (`0.996–0.998` non-tie retention).
  3. **Low-Data Sample-Efficiency Curve (`scripts/ext_low_data.py` → `results/ext_low_data/`):** Evaluated nested stratified pools `N ∈ {128, 256, 512, 1024, 2048}` at fixed `G=1,000` and early-stopped dev CE/acc, demonstrating `8×–16×` label efficiency at `N=128–256`.
  4. **Optimizer Geometry Suite (`scripts/ext_optimizers.py` → `results/ext_optimizers/`):** Tuned hyperparameters strictly on pilot dev (`seeds 100–102`, `K=5`), then evaluated `SGD+Mom(0.9)` (erases `LLM→Num`), backprop-free `MeZO` (`G_fwd=1k/5k`, `+14.1` dev pts from `T_{10}` over `θ0` MeZO), `Muon` (`W1` only matches/edges AdamW; `W1+W2` hurts), and `AdamW + L2-SP` (`λ=1`) on `main` `mlp`, low-data pools, and convex `logreg` `G=4,000`.
- **Final `$0` micro-checks & publication figures (`results/final_micro_checks.{json,md}`, `figures/ext_*.png`):**
  - **`scripts/ext_final_micro_checks.py`:** Ran (1) `attn640` + L2-SP Plain (`λ ∈ {0, 0.1, 1.0, 5.0}`), showing `λ=5` fixes Seed-3 overfitting (`0.6743 → 0.694` dev), shrinks base margins `|z_unneg|` (`4.515 → 3.825`), boosts `DirFlip` (`0.083 → 0.125`), and lifts exploratory `test*_neg` (`0.6809 → 0.6943`); (2a) `test*_neg` (`n=371`) confound-free ablations (`Uniform 1/L` drops `N_G(T_2)`/`N_G(T_3)` by `+1.62` pts vs `-0.59` on `N_G(θ0)`); (2b) minimal-pair margin inflation (`|z_unneg|` `2.48 → 4.52`); (2c) low-data early-stop step `g*`; and (3) `SGD+Mom` vs `AdamW` unit-survival check (`SGD+Mom` shrinks top-2 LLM `W1` norm ratio to `0.210±0.047` vs AdamW `1.005±0.007`).
  - **`scripts/plot_extensions.py`:** Generated all 5 300-DPI extension figures in `figures/` (`ext_scaling_ladder.png`, `ext_random_baselines.png`, `ext_low_data_curve.png`, `ext_attn_circuit_probe.png`, `ext_optimizers.png`). Merged exploratory results into `REPORT.md`, `LAB_NOTEBOOK.md`, `GEMINI.md`, and `AGENT_BRIEF.md`.

## 2026-12-13: Experiment-Structure Diagrams, Cohesive `REPORT.md` Polish, and Elephant / Goldfish Audit ($0)
- **Chart regeneration and structure diagrams (`scripts/plot_diagrams.py`, `scripts/plot_extensions.py`):** Refreshed all 5 extension plots (`ext_scaling_ladder.png`, `ext_random_baselines.png`, `ext_low_data_curve.png`, `ext_attn_circuit_probe.png`, `ext_optimizers.png`) at 300 DPI with label-overlap fixes and clear `main test` vs. exploratory `test*` markers, and added two experiment-structure diagrams: `figures/fig_pipeline_orders.png` (data splits, stateless round loop, four paired conditions, matched-`K` rule, and controls) and `figures/fig_scaling_and_probes.png` (Rungs 1–4 architectures, `attn640` circuit probes, and `$0` CPU mechanism suites). Verified all 15 PNGs in `figures/` are non-empty and visually legible.
- **`REPORT.md` restructuring & polish:** Integrated the frozen main study, scaling ladder (Rungs 1–4), surgical `attn640` circuit probes, 50-seed and feature-permutation baselines, low-data efficiency curves, trajectory alignment, optimizer geometry, and cross-editor/tool Pareto results into a cohesive 6-section narrative with explicit upfront notation/split definitions, embedded structure diagrams and figures, and compact reference tables.
- **Elephant (numeric/provenance) & Goldfish (clarity/style) audit:** Cross-checked every metric against `results/main/tables.md`, `results/ext_trajectories/summary.json`, `results/overnight_digest.md`, `results/zero_dollar_digest.md`, `results/final_micro_checks.json`, and `circuit_probe.md`, correcting three discrepancies in `REPORT.md` (`calc` `K=5` `Init USD` `$1.48 → $1.52`, `K=2` `H2` feedback net range `+5..+18 → +5..+15`, and `K=2` `Num→LLM` dev gap lower bound `-0.0025 → -0.0035`, while keeping the verified `attn640` `K=3` dev gap SD `±1.15` pp from `final_micro_checks.json`). Eliminated all em dashes, semicolons, `what`/`with` sentence openers, gerund/participle openers, and local `file://` links inside `REPORT.md`.

## 2026-12-13: +3 Seeds (`s5–s7`, Total `n = 8`) on Rung 3 (`deepmlp`) and Rung 4 (`attn640`)
- **Run execution (`logs/ext_plus3_seeds567.log`):**
  - Executed `--seeds 5 6 7` under the exact Rung 3 (`deepmlp`, `lr=3e-4, wd=0.01`) and Rung 4 (`attn640`, `lr=3e-4, wd=0.0`) protocol (`main` phase, `k_init=3`, `k_post=2`, `--editor gemini --editor-model gemini-4-neon --editor-thinking medium --max-workers 1`, no tools), then restored `"seeds": [0, 1, 2, 3, 4, 5, 6, 7]` in both `config.json` files without touching `seed0–seed4` trajectory records.
  - **Wall & round outcomes:** `deepmlp` s5–s7 took `1,759 s` (`12 acc / 3 rej / 0 inv`, `$5.1235`); `attn640` s5–s7 took `1,726 s` (`14 acc / 1 rej / 0 inv`, `$6.0747`).
  - **Verification & spend (`scripts/verify_gemini_runs.py`, `scripts/gemini_spend.py results/`):** All 5 Gemini folders pass byte-exact deterministic replay (`max_ce_err = 0.00e+00`, `max_adamw_diff = 0.00e+00`; `deepmlp` 8-seed `40` rounds = `35 acc / 5 rej / 0 inv`, `$13.1876`; `attn640` 8-seed `40` rounds = `36 acc / 3 rej / 1 inv`, `$16.5141`; grand total Gemini spend across `results/` = **`$48.1343`** over `135` recorded rounds).
- **Updated 8-seed statistics (`scripts/analyze.py`, `scripts/report.py`, `scripts/analyze_trajectories.py --all`, `scripts/analyze_attn_forensics.py`, `scripts/ext_attn_circuit_probe.py`):**
  - **Rung 3 (`deepmlp`, `n = 8` seeds `0–7`):**
    - `dev`: `Num only` `0.6703 ± 0.0081`, `LLM only (K=3)` `0.6669 ± 0.0085`, `Num→LLM (K=2)` `0.6717 ± 0.0089`, `LLM→Num (K=2 matched)` `0.6897 ± 0.0143`, `LLM→Num (K=3)` `0.6881 ± 0.0130`.
    - Paired `dev` sign-flip tests: `LLM→Num (K=3) − Num only` = `+0.0178 ± 0.0172` (`CI [+0.0034, +0.0322]`, `7/8` positive, **`p = 0.03125`**); matched `K=2` `Δ_s` = `-0.0179 ± 0.0208` (`CI [-0.0353, -0.0006]`, `6/8` negative, **`p = 0.04688`**).
    - Exploratory `test*`: `Num only` `0.6498 ± 0.0054`, `LLM→Num (K=2)` `0.6728 ± 0.0072` (`+0.0229 ± 0.0079`, `8/8`+, **`p = 0.00781`**), `LLM→Num (K=3)` `0.6713 ± 0.0070` (`+0.0215 ± 0.0089`, `8/8`+, **`p = 0.00781`**), matched `K=2` `Δ_s` = `-0.0209 ± 0.0089` (`8/8`−, **`p = 0.00781`**), unique-sentence sign test (`K=3`) = `288` vs `221` (`p = 0.0034`).
  - **Rung 4 (`attn640`, `n = 8` seeds `0–7`):**
    - `dev`: `Num only` `0.6802 ± 0.0077`, `LLM only (K=3)` `0.6919 ± 0.0082`, `Num→LLM (K=2)` `0.6921 ± 0.0146`, `LLM→Num (K=2 matched)` `0.7129 ± 0.0169`, `LLM→Num (K=3)` `0.7189 ± 0.0114`.
    - Paired `dev` sign-flip tests: `LLM→Num (K=3) − Num only` = `+0.0387 ± 0.0101` (`CI [+0.0303, +0.0471]`, **`8/8`** positive, **`p = 0.00781`**); matched `K=2` `Δ_s` = `-0.0208 ± 0.0168` (`CI [-0.0348, -0.0067]`, `7/8` negative, **`p = 0.03125`**); `LLM only (K=3) − Num only` = `+0.0118 ± 0.0069` (`7/8`+, **`p = 0.01563`**).
    - Exploratory `test*`: `Num only` `0.6763 ± 0.0119`, `LLM→Num (K=2)` `0.6977 ± 0.0174` (`+0.0213 ± 0.0221`, `7/8`+, **`p = 0.03906`**), `LLM→Num (K=3)` `0.7011 ± 0.0140` (`+0.0248 ± 0.0191`, `7/8`+, **`p = 0.02344`**), matched `K=2` `Δ_s` = `-0.0146 ± 0.0247` (`7/8`−, `p = 0.1328`), unique-sentence sign test (`K=3`) = `511` vs `449` (`p = 0.04892`).
    - Updated `circuit_probe.md`: `dev_neg` `neg→sent` attention mass = `0.332–0.355` pre-AdamW and `0.359–0.379` post-AdamW (vs `0.136` uniform and `0.124` `Num only`); `Uniform 1/L` drops `dev_neg` by `+3.06` (`K=2`) and `+3.81` pp (`K=3`) vs `+0.56` pp (`Num only`).
- **Full `n = 8` propagation across `$0` CPU suites, figures, `REPORT.md`, `README.md`, and `pdf/REPORT.pdf`:**
  - Updated `scripts/ext_random_baselines.py`, `scripts/ext_low_data.py`, `scripts/ext_final_micro_checks.py`, `scripts/ext_attn_circuit_probe.py`, `scripts/analyze_attn_forensics.py`, and `scripts/plot_diagrams.py` to include seeds `0–7` on Rungs 3 and 4, and executed all suites in parallel (`max replay diff = 0.00e+00`, `digest_diff < 5e-5`).
  - **8-seed `ext_random_baselines`:** `deepmlp` (`K=2`) reaches the **100th percentile** on both dev (`+2.66 SD`) and `test*` (`+4.20 SD`); `attn640` (`K=3`) reaches **100th percentile** on both dev (`+4.20 SD`) and `test*` (`+2.39 SD`, `98th` at `K=2`).
  - **8-seed `ext_low_data`:** `N = 128` (`16×` fewer labels) under dev-CE early stopping still beats `N = 2,048 Num only` on both `deepmlp` (`0.6816` vs `0.6703` dev) and `attn640` (`0.6978` vs `0.6802` dev), and `N = 256` beats `N = 2,048` at fixed `G = 1,000` on both (`0.6845` and `0.6810`).
  - **8-seed `ext_final_micro_checks` (`attn640`):** `L2-SP` (`λ = 5`) trims `|z_unneg|` (`3.982 → 3.341`), raises minimal-pair `DirFlip` (`0.052 → 0.078` at `K=2`, `0.081 → 0.112` at `K=3`), holds `K = 2` dev at `0.7132 ± 0.0122`, and lifts `test*_neg` from `0.6813` to `0.6867`.
  - Regenerated all 300-DPI extension figures and diagrams (`scripts/plot_extensions.py`, `scripts/plot_diagrams.py`), consolidated Rungs 3–4 at `n = 8` throughout `REPORT.md` and `README.md`, and re-exported `pdf/REPORT.pdf`.

## 2026-12-13: Final Cleanup Pass for REPORT_POLISHED.md, Figures 8/13, and PDF Export ($0)
- **8-seed `attn640` L2 vs. L2-SP control (`scripts/ext_attn_l2_control.py`):** Saved full `s0–7` metrics (`K = 2` and `K = 3`, `wd = 0`, zero-centered L2 `λ ∈ {0.1, 1.0, 5.0}`, full `L2-SP`, and circuit-only `L2-SP`) to `results/ext_optimizers/attn640_l2_vs_l2sp.{json,md}`.
- **Polished report & minor figure fixes:** Merged and finalized `REPORT_POLISHED.md` (clean Unicode math, valid split JSON patch snippets, 10-column Table 4a, `Zero-L2` / `Num -> LLM` reconciliations, and Goldfish style enforcement) and regenerated `figures/ext_optimizers.png` and `figures/ext_attn_tensor_asymmetry.png` via `scripts/plot_extensions.py --only optimizers asymmetry`.
- **PDF export & verification:** Exported `pdf/REPORT_POLISHED.pdf` (23 pages, `7,076,744` bytes via `scripts/export_report_pdf.py`) with passing Goldfish regex and JSON validation checks.

## 2026-12-13 — GPT-6.2 Astra replication setup for R3 and R4

The [launcher](scripts/run_astra.py) pairs `deepmlp` and `attn640` with the original Gemini seeds 0–4. It copies the archived initial and AdamW checkpoints to `results/ext_scale_<arch>_gpt-6.2-astra/` and checks every first prompt against the corresponding Gemini prompt. This avoids small differences in the local PyTorch initialization and AdamW replay. The editor uses `gpt-6.2-astra` with medium reasoning effort and no tools. Each seed gets three rounds from initialization and two after AdamW, for 50 rounds in all.

From the repo root, run `caffeinate -i .venv/bin/python scripts/run_astra.py` on macOS and enter the OpenAI key at the hidden prompt. Repeat the command to resume. Use `--prepare` to stage and check the inputs offline. The local environment uses Python 3.12.12 and PyTorch 2.14.1.

The [analysis](scripts/analyze_astra.py) uses each retained edit from initialization for LLM only and as the starting point for 1,000 steps of fresh AdamW. Compare all three conditions at $K=2$. Only LLM only and LLM → Num reach $K=3$. Each architecture gets `summary.csv` and `summary_with_test.json`, including exploratory test scores. No separate Num only condition is run.

**Offline verification** used archived Gemini answers in a temporary directory. All 50 prompts, patch outcomes and retained parameter arrays matched. Local training reproduced all 30 matched $K=2$ dev accuracies. Four of 240 accuracy comparisons across all splits and budgets differed by one to three predictions on `deepmlp`. This verifies the setup and provides no Astra performance measurements.

## 2026-12-13 — Completed Astra runs

All 50 requests returned `gpt-6.2-astra` on the first attempt. R3 had 22 accepted and 3 invalid proposals. R4 had 19 accepted and 6 invalid proposals. All nine invalid proposals referenced missing vocabulary entries and consumed a round. No valid proposal was rejected. [Replay](logs/astra_r3_r4_checks.json) matched all stored prompts, patch decisions, feedback losses and retained weights. The [standard token rates](https://developers.openai.com/api/docs/models/gpt-6.2-astra) give an estimated USD 6.02 for R3 and USD 8.26 for R4.

Accuracy in percent, mean ± sample SD across seeds 0–4. Test scores are exploratory. At $K=2$ all three conditions get the same edit budget.

| Condition | R3 dev | R3 test* | R4 dev | R4 test* |
| --- | ---: | ---: | ---: | ---: |
| LLM only | 67.50 ± 0.75 | 66.74 ± 0.73 | 71.15 ± 0.80 | 70.21 ± 0.74 |
| LLM → Num | 68.00 ± 0.49 | 65.62 ± 0.45 | 70.99 ± 0.88 | 70.15 ± 0.56 |
| Num → LLM | 67.45 ± 1.01 | 65.55 ± 0.37 | 69.95 ± 0.50 | 69.65 ± 0.53 |

The [R3](results/ext_scale_deepmlp_gpt-6.2-astra/summary.csv) and [R4](results/ext_scale_attn640_gpt-6.2-astra/summary.csv) tables include the additional third initialization edit. The [paired comparison](logs/astra_r3_r4_comparison.csv) uses the same five seeds from Gemini's archived `ext_trajectories/summary.json`. The small local replay differences above apply to comparisons with archived training scores.

The [run log](logs/astra_r3_r4.log) and [JSONL](logs/astra_r3_r4.jsonl) were reconstructed from saved files using UTC modification times, including rounds completed before logging began. For each JSONL round, append `_prompt.txt`, `_response.txt`, `_params.npz` or `.json` to its `base` path. Only valid patches have a separate `_patch.json`. The full raw text of invalid proposals is in the response files. Use `.venv/bin/python scripts/astra_log.py --five` to rebuild the five-seed logs.

## 2026-12-13 — Astra extension to all eight Gemini seeds

Gemini has three initialization edits and two post-training edits for each of seeds 0–7 on both architectures. The [launcher](scripts/run_astra.py) now copies the original five Astra seeds into separate `_n8` folders and schedules only the 30 additional rounds for seeds 5–7. Run this command from the repository root to start or resume.

```sh
caffeinate -i .venv/bin/python -u scripts/run_astra.py 2>&1 | tee -a logs/astra_r3_r4_n8_terminal.log
```

The [event log](logs/astra_r3_r4_n8.log) and [JSONL](logs/astra_r3_r4_n8.jsonl) cover all eight seeds, including the original 50 rounds. Check the final count for completion. The launcher writes a new paired comparison CSV after both architectures have finished scoring. The dry run verified all 32 starting prompts and the copied five-seed records.

## 2026-12-14 — Eight-seed Astra results

The [extension terminal log](logs/astra_r3_r4_n8_terminal.log) records a connection reset during the TLS handshake for R3 seed 7 after 60 completed rounds. The resumed run skipped all 60 and completed the remaining 20. [Verification](logs/astra_r3_r4_n8_checks.json) confirmed 80 distinct response IDs, all retained weights and feedback losses, and unchanged seeds 0–4. R3 had 36 accepted and 4 invalid proposals. R4 had 32 accepted and 8 invalid proposals. All 12 invalid proposals consumed their rounds. Estimated API cost was USD 8.46 for seeds 5–7 and USD 22.74 across all seeds.

Accuracy in percent, mean ± sample SD across seeds 0–7 at $K=2$. Test scores are exploratory.

| Condition | R3 dev | R3 test* | R4 dev | R4 test* |
| --- | ---: | ---: | ---: | ---: |
| LLM only | 67.32 ± 0.64 | 66.69 ± 0.64 | 70.91 ± 0.81 | 69.96 ± 0.72 |
| LLM → Num | 67.95 ± 0.42 | 65.66 ± 0.36 | 70.90 ± 0.77 | 70.06 ± 0.79 |
| Num → LLM | 67.14 ± 0.99 | 65.30 ± 0.74 | 69.71 ± 0.64 | 69.62 ± 0.45 |

The [paired comparison](logs/astra_r3_r4_n8_comparison.csv) includes individual seed accuracies for both editors and the paired differences in percentage points. The [R3](results/ext_scale_deepmlp_gpt-6.2-astra_n8/summary.csv) and [R4](results/ext_scale_attn640_gpt-6.2-astra_n8/summary.csv) summaries also include macro-F1, cross-entropy and the third initialization edit.


## 2026-12-14 — Final report and offline analyses

[REPORT.md](REPORT.md) is the manuscript source. [The typeset PDF](pdf/REPORT.pdf) has eight main pages, including Contributions, followed by one page of references. The authors follow the proposal. Individual roles are based on the available project record and need author confirmation.

The original frozen endpoint remains R2 Claude at ten rounds. The seven two-round comparisons are exploratory. A positive order effect in the paper is the proposal’s difference with its sign reversed. The eight-seed Astra directories include seeds 0–4 once. No live editor requests were made in this analysis.

To reproduce from the saved trajectories, run these commands from the repository root with the project environment. The current build uses Python 3.12, PyTorch 2.14.1, NumPy 2.4.2, SciPy 1.17.0, pandas 3.0.0, scikit-learn 1.8.0, Matplotlib 3.10.8, pypdf, Pandoc and pdfLaTeX. The NeurIPS 2024 style file in `paper/` is the copy used for the project proposal.

```sh
.venv/bin/python scripts/report_analysis.py
.venv/bin/python scripts/report_diagnostics.py
.venv/bin/python scripts/report_lexical.py
.venv/bin/python scripts/report_retrain.py
.venv/bin/python scripts/report_hypotheses.py
.venv/bin/python scripts/report_crossed.py
.venv/bin/python scripts/report_inference.py
.venv/bin/python scripts/plot_report.py
.venv/bin/python tests/test_report.py
.venv/bin/python tests/test_report_inference.py
.venv/bin/python scripts/build_report.py --zip ../outputs/weight_editing_report_latex.zip
```

- [Paired statistics](results/report_analysis/contrasts.csv) use exact two-sided sign flips and Holm correction for the seven development order comparisons. [Crossed bootstrap](results/report_analysis/bootstrap.csv) resamples seed IDs and test sentence IDs independently, sharing the draws across methods. The frozen order effect was +1.03 pp, with a 95% crossed percentile interval of [−0.04, 2.10].
- [Replay audit](results/report_analysis/replay.csv) found three one-prediction count differences in 870 checks. Gemini R3 seed 3 at two rounds lost one correct test prediction in replay. Seed 1 at three rounds gained one on each split. The paper retains archived final scores. Separately, the original `test_option_b.py` requires byte equality with a pilot MLP after AdamW. Seed 100 differed by at most 4.47 × 10⁻⁸ per weight with zero label changes on the pool, development or test split. No tolerance or checkpoint was changed.
- [Edit outcomes](results/report_diagnostics/edits.csv), [paired corrections](results/report_diagnostics/post.csv), [R4 uniform attention](results/report_diagnostics/r4_attention.csv) and [changes to tensors](results/report_diagnostics/r4_tensors.csv) use the first two editing rounds. Counts of corrections refer to predictions summed over seeds.
- [Lexical analysis](results/report_lexical/summary.csv) covers 2,250 fixed feature permutations, with [225 paired AdamW continuations](results/report_lexical/retrained.csv). The first five of the 50 permutations per checkpoint are used for retraining. The [R1 polarity probe](results/report_lexical/linear_correlations.csv) compares weight contrasts with log document-frequency ratios outside the feedback subset. For 101 features absent from feedback, mean Spearman correlation rose from −0.046 to 0.655 after two edits.


## 2026-12-14 — Statistical follow-up

The [significance supplement](SIGNIFICANCE.md) distinguishes the original five-seed test, seven exploratory two-round comparisons and post hoc averages. All computations used existing weights and labels with no editor requests. The command list above now includes the follow-up. With verified correctness matrices already present, `scripts/report_crossed.py --reuse` skips reconstruction.

- Increasing the crossed bootstrap to 50,000 draws gave [−0.08, 2.13] pp for the original Claude test order difference (+1.03 pp). This supersedes the 10,000-draw bounds above. Separate analyses of seeds and sentences can look more conclusive because they condition on the other factor.
- Of 500 correct-count checks for the new inference subset, 499 matched. One correct prediction differed in Gemini R3 Test† at two rounds, as in the earlier audit. No archived measurements were overwritten.
- The seven-row mean was +1.63 pp on development and +1.26 pp on Test†. The paired block sign test gave an adjusted p-value of 0.0264 within 27 exploratory aggregate tests and 0.0879 when including 63 individual tests. No single development order test survived Holm correction across seven settings.
- The seed-level primary analysis is unchanged. With eight or fewer nonzero pairs the smallest attainable two-sided p-value cannot clear the first Holm threshold of 0.05/7. We did not change the direction or threshold after seeing the outcomes.

## 2026-12-14 — Low-data and optimizer comparisons in the conference paper

The [revised paper](REPORT.md) retains the original order tests. Both added comparisons are exploratory and use archived runs. No new editor requests were made.

- **Training labels (Table 4).** Recomputed paired differences from [per-seed learning curves](results/ext_low_data/summary.json). For each seed and method we chose minimum development CE among steps 0, 50, 100, 200, 400, 600 and 1,000, breaking ties by higher development accuracy then earlier step. On R1–R4 the 128-label Gemini hybrid minus 2,048-label Num had mean Test† differences of +0.82, +0.60, +0.85 and +0.03 pp. With 1,000 steps fixed the same differences were −2.21, −1.06, −1.65 and −3.16 pp. Step zero won selection for two R1 hybrids and one R4 hybrid. On R4 the selected hybrid won three of eight pairs, with an unadjusted paired 95% $t$ interval of [−0.91, 0.98] pp conditional on the sentences. The 128 examples are the feedback subset and share the full pool’s vocabulary. The same checkpoint selection left Claude R2 at −3.55 pp. Astra was absent from this control.
- **Optimizer (Section 5.1).** Compared the same five ten-round Claude R2 checkpoints with [row measurements](results/final_micro_checks.json) and [optimizer baselines](results/ext_optimizers/summary.json). Mean cosine similarity to the two edited first-layer rows was 0.996 for AdamW and 0.554 for momentum SGD after 1,000 steps. The differences between the two gains over their respective random starts were 21, 28, 9, 10 and 19 correct predictions out of 1,821, averaging +0.96 pp in favor of AdamW (unadjusted two-sided sign-flip $p=0.0625$). Learning rates and decay rules varied together with optimizer choice.
- **Reproduction.** The two report test commands and the build command above check the curves, row summaries, gains, revised table numbering and page budget. All nine tests passed. A clean two-pass build of the standalone LaTeX archive matched the PDF text on eight main pages and one references page.

## 2026-12-14 — Separate ordering analyses by editor

Following the request to keep the editors separate, the [paper](REPORT.md) and [supplement](SIGNIFICANCE.md) now report Claude, Gemini and Astra independently. The earlier pooled outputs under `results/report_inference/` are historical. They do not supply the revised editor averages. This offline run used existing trajectories, archived accuracy and replayed correctness matrices. No editor calls were made.

- [Rung results](results/report_by_editor/rungs.csv) include exact two-sided paired tests, wins, ties, unrounded-count rankings and Holm adjustment within editor, budget and split. At two rounds no individual development rung passed. Gemini R3 on reused test passed within the four Gemini test rungs ($p=0.03125$), with $p=0.09375$ under the wider sensitivity check.
- [Within-editor averages](results/report_by_editor/panels.csv) give equal weight to each included rung and one shared sign per seed ID. The broader check includes both splits and all individual and average two-round order tests, separately for each editor. Development gains were +1.92 pp across Gemini R1–R4 (14 tests, adjusted $p=0.01367$), +1.00 pp across Astra R3–R4 (six tests, $p=0.1875$) and +1.74 pp on Claude R2 alone (two tests, $p=0.125$). These selections are retrospective. The original Claude ten-round inference remains separate.
- [Matched editor interactions](results/report_by_editor/interactions.csv) use Gemini minus Astra on R3 and R4, verified against identical starting weights, AdamW baselines and first prompts. R3 Test† gave $p=0.03125$ over the four interactions and $p=0.171875$ over the broader 22 comparisons. No development interaction cleared 0.05. The two-round R2 pilot and Claude main seeds differ.
- Ten tests passed. The submission archive compiled independently to eight main pages plus references, with identical page text and no LaTeX warnings or overflows.

Reproduce from the saved per-seed and crossed results in the repository root.

```sh
.venv/bin/python scripts/report_by_editor.py
.venv/bin/python -c 'from scripts.plot_report import order; order()'
.venv/bin/python tests/test_report.py
.venv/bin/python tests/test_report_inference.py
.venv/bin/python scripts/build_report.py --zip ../outputs/weight_editing_report_latex.zip
```

## 2026-12-14 — Standalone methods, decision changes and presentation

Revised the [paper](REPORT.md) around comparisons with each standalone classifier. The [statistical supplement](SIGNIFICANCE.md) records all 24 two-round test comparisons, the earlier separate ordering analyses and the new diagnostics. All analyses used existing checkpoints or predictions. No new model calls were made.

- [Six pairs per setting](results/report_pairs/test.csv). Exact two-sided seed sign flips, 50,000 crossed bootstrap draws, leave-one-seed-out ranges and Holm corrections within each editor and rung. On Gemini R3, editing first beat all alternatives on all eight seeds. On Astra R4, each edited method beat Train only on all eight seeds. Astra R3 editing alone beat Train only on all eight seeds, though its crossed interval includes zero. The seven within-setting rejections at 0.046875 each had adjusted probabilities of 0.09375 when grouping all 12 tests per editor.
- [Shared starting decisions](results/report_decisions/shared.csv). We fixed the seed and sentence and selected cases where both editors agreed against the trained baseline. We resampled seeds and sentences jointly across editors and recomputed conditional rates. On R3 Test† the Gemini start preserved 76.4% of shared correct predictions versus 26.3% for Astra. The Astra start repaired 79.6% of shared mistakes versus 31.2% for Gemini. These conditional analyses describe the fitted models.
- [Astra R4 threshold control](results/report_decisions/threshold.csv). With eight paired seeds and the same 1,821 test sentences, 2,068 decisions changed during training. A threshold chosen on development predictions reproduced 1,361 changes and introduced 788 others. The trained model improved ROC AUC on every seed. Correct counts for both underlying models were checked against the saved prediction matrices.
- [Development selection](results/report_stopping/summary.csv). One shared step per training procedure left the Gemini R4 128-label arm 0.65 pp below full-data Train only. Separate per-seed selection left it 0.03 pp ahead. The full-label edited arm beat the small-label arm by 2.34 pp under per-seed selection.
- Redesigned the figures and tables to separate these questions. We verified all 22 report tests, the rendered pages and the standalone LaTeX archive. Eight main pages include contributions. References occupy page nine.

Run from the repository root with the saved analysis inputs.

```sh
.venv/bin/python scripts/report_pairs.py
.venv/bin/python scripts/report_decisions.py
.venv/bin/python scripts/report_threshold.py
.venv/bin/python scripts/report_stopping.py
.venv/bin/python scripts/plot_report.py
.venv/bin/python -m unittest discover -s tests -p 'test_report*.py'
.venv/bin/python scripts/build_report.py --zip ../outputs/weight_editing_report_latex.zip
```

## 2026-12-14 — Conference report layout and Claude appendix

The [report](REPORT.md) now leads with the two-round, eight-seed comparisons on R3 and R4. Section 5 separates the effect of changing order from the effect of adding training. Sections 6 and 7 examine individual predictions, label counts and optimizers. Section 8 reports the matched interactions from [the ordering analysis](results/report_by_editor/interactions.csv) and gives the broader 22-comparison sensitivity check. The original Claude R2 protocol, hypotheses, accuracy table and learning curve are in Appendix A. No model calls or new training runs were made.

- Matplotlib now uses the PGF backend with pdfLaTeX. Ghostscript renders the Markdown previews from the same vector figures. A new diagram shows the four paths, and the recall plot shows all eight paired seeds with common axes. The supplied example paper was used only as a visual reference.
- Ran `.venv/bin/python scripts/plot_report.py`, `.venv/bin/python scripts/build_report.py --zip ../outputs/weight_editing_report_latex.zip` and `.venv/bin/python -m unittest discover -s tests -p 'test_report*.py'`. All 23 tests passed. Inspected all nine rendered pages. A separate two-pass pdfLaTeX build from the archive reproduced the text of every page with no overflowing boxes or missing characters.
- Seven main pages include contributions. References occupy page eight, followed by the single-page appendix. The earlier manuscript and figures are saved locally in `../outputs/before_layout_revision.zip`.

## 2026-12-14 — Conventional training baseline and template check

- Verified the NLP project brief's NeurIPS 2024 template link and matched the repository style byte for byte to the original proposal archive. Removed the heading font overrides from the build script. The report and proposal use the same Times-family bold section headings.
- The paper now compares each edited method with Train only before interpreting order. Figure 2 shows all twelve paired gains and crossed intervals. Table 2 highlights the five gains that passed Holm correction within the six pairs per editor and architecture. All five won on eight seeds, with adjusted p of 0.046875 within six pairs and 0.09375 within twelve. The original order and continuation plot remains in the statistical supplement.
- No new API calls or training. Used the saved scores in `results/report_pairs/test.csv`. Generated the figure using `.venv/bin/python -c 'from scripts.plot_report import train_only; train_only()'`, built the standalone archive with `.venv/bin/python scripts/build_report.py --zip ../outputs/weight_editing_report_latex.zip` and ran `.venv/bin/python -m unittest discover -s tests -p 'test_report*.py'`. All 24 tests passed. Reviewed all nine rendered pages and verified a fresh two-pass pdfLaTeX build against the saved PDF. Prior version saved in `../outputs/before_train_only_revision.zip`.
