# Overnight Execution Specification: Options A, B, and C

This document is the authoritative specification for the Antigravity IDE subagents and the unattended overnight runner (`scripts/run_overnight.sh`). **Do not deviate from these specifications, folder paths, or safety rules.**

---

## 0. Global Invariants & Hard Guardrails (All Agents Must Obey)

1. **You are the harness, NEVER the editor.** Every editing round MUST go through the stateless `run_trajectory` / `call_editor*` harness in `src/editor.py`. Never read a prompt and write a patch yourself.
2. **Frozen study is read-only.** NEVER modify `protocol.json`, `results/main/`, or `results/pilot/`. All new outputs go into new `results/ext_*/` or `results/*_<model>/` directories.
3. **Never delete trajectory folders.** Saved per-round files ARE the experimental record. All runners are resumable; re-running continues from the last saved round.
4. **Smoke tests stay out of `results/`.** Framework and patch-grammar smoke tests MUST use `--editor gemini --editor-model gemini-3.8-flash --editor-thinking low` with `K=1` in a temporary scratch directory (e.g., `/tmp/wsp_smoke_*`). Never leave smoke-test artifacts inside `results/`.
5. **Public-repo secret hygiene.** Remote `https://github.com/WeightEditing/LLMWeightEditing` is **public**. NEVER print, log, echo, stage, or commit `.env` or `GEMINI_API_KEY`.
6. **Git commit rules.**
   - Author identity: `Mikhail Zhernevskii <73651616+mishazher@users.noreply.github.com>`
   - **NEVER** add a `Co-Authored-By` trailer.
   - Do not push until the user reviews, unless explicitly instructed.
7. **macOS / zsh environment.** Use `.venv/bin/python`. Quote globs (`--include='*.md'`), use `printf '%s'` instead of `echo` for JSON, use `sed -i ''` for in-place edits, and keep `/etc/ssl/cert.pem` for Gemini HTTPS requests.
8. **Isocompute & Matched-Budget Invariants.**
   - **Strict matched-$K$ ordering:** Whenever `llm_from_init` runs for `K=3` and `num_to_llm` runs for `K=2`, compute the primary paired ordering gap $\Delta_s$ strictly at **matched `K=2`** (re-running AdamW from saved `round02` for $N_G(T_2(\theta_0))$), and report `round03` separately as an extended `LLM only` / `LLM→Num` curve point.
   - **Never cap `maxOutputTokens` to throttle Gemini.** Control Gemini cost via `thinkingLevel` (`medium`/`high`) and `--max-tool-calls`, and compare editors on Pareto curves across four compute axes: (a) target FLOPs / forward-example equivalents (`1×` forward, `3×` forward+backward, plus private sandbox forward passes parsed from `roundNN_toolcalls.jsonl` for `numpy` runs), (b) cumulative editor output+thinking tokens, (c) cumulative USD (exact for Claude; computed from logged input/cached/output tokens for Gemini), and (d) wall-clock seconds.

---

## 1. Option A — Free Trajectory, Budget & Cleanup Pack ($0)

**Owner:** Subagent 1 (initial run on `results/main/` before overnight compute), **AND automatically re-run at the end of `scripts/run_overnight.sh` (plus morning wrap-up)** once Options B and C complete so every new scaling rung and Gemini run gets the exact same trajectory and budget analysis.

### 1.1 Exact Deliverables
1. **Inspect dirty working tree first:** Run `git status -s` and `git diff --stat`. Verify `.env` is untracked/ignored. Stage and commit the pending Gemini backend files (`src/editor.py`, `scripts/run_editing.py`, `GEMINI.md`) as a clean commit before adding Option A files.
2. **Create & run `scripts/analyze_trajectories.py`** (designed to accept `--targets` / auto-discover completed `results/main/`, `results/ext_scale_*/`, `results/pilot_*/`, and `results/ext_tools_numpy_*/` folders) saving all outputs (JSON + summary Markdown tables + PNG figures) to `results/ext_trajectories/`:
   - **Initial pass (Subagent 1):** Load saved checkpoints for seeds `0..4` from `results/main/seed<s>/` (`θ0`, `T_K(θ0)` rounds `1..10`, `N_G(θ0)`, `T_K(N_G(θ0))` rounds `1..10`).
   - Deterministically replay AdamW (`lr=3e-4`, `wd=0.01`, `batch=64`, `G=1000`, batch order seeded by `10000+seed`) from `θ0` and from `T_K(θ0)`, recording snapshots at steps `[0, 1, 5, 10, 25, 50, 100, 200, 300, 400, 600, 1000]`. Assert that the replayed `N_G(θ0)` matches the saved `num_only` weights to numerical precision (`max abs diff < 1e-5`).
   - **Metric 1 — Direction Alignment:** For each editing round $k$ (in both `LLM only` and `Num→LLM`), compute cosine similarity between $\Delta\theta_k = \theta_k - \theta_{k-1}$ and:
     - $-\nabla\mathcal{L}_{\text{fb}}(\theta_{k-1})$ (128-sentence feedback set)
     - $-\nabla\mathcal{L}_{\text{pool}}(\theta_{k-1})$ (2,048-sentence training pool)
     - $-\nabla\mathcal{L}_{\text{dev}}(\theta_{k-1})$ (872-sentence dev set)
     Compute both on the full parameter vector and on `W1` (or `E` / attention tensors for `attn640`) alone.
   - **Metric 2 — Magnitude, Sparsity & Effective Rank:** Per round/step, compute $\|\Delta\theta\|_2$, fraction of changed weights ($|\Delta w| > 10^{-6}$), effective rank of $\Delta W_1$ (or $\Delta E$) ($\exp(H(p_i))$ where $p_i = \sigma_i^2 / \sum_j \sigma_j^2$), and per-hidden-unit L2 norms for `θ0`, `T_K(θ0)`, `N_G(θ0)`, and `N_G(T_K(θ0))`.
   - **Metric 3 — Lexicon-Unit Survival (`LLM→Num`):** Cosine similarity per hidden unit (or embedding dim for `attn640`) between `T_K(θ0)` and `N_G(T_K(θ0))`, reporting separately for the top-2 largest-norm LLM units vs. the remaining units.
   - **Metric 4 — Four-Axis Budget Convergence Curves:** Dev and test accuracy plotted against (a) target FLOPs / forward-example equivalents (including private `numpy` sandbox forward passes), (b) cumulative editor output+thinking tokens, (c) cumulative USD (with iso-cost `$0.50` / `$1.00` and iso-round `K=1, 2, 3` slices), and (d) wall-clock seconds—including an **early-stopped AdamW** control within the 181 s wall-clock budget alongside the existing 50k-step control.
   - **Metric 5 — Paired McNemar Test:** Compare `LLM→Num` vs. `Num only` per sentence on the SST binary test set (`1,821` sentences, `data.load(include_test=True)`) across seeds `0..4`. Report per-seed discordant counts `(b, c)`, pooled counts, and exact binomial / continuity-corrected $\chi^2$ p-values.
3. **Post-Overnight Re-run (Automatic at end of `scripts/run_overnight.sh`):**
   - Once both Stream 1 (Claude) and Stream 2 (Gemini) finish, `scripts/run_overnight.sh` automatically re-runs `.venv/bin/python scripts/analyze_trajectories.py --all` so `results/ext_trajectories/` is updated with all Option B rungs (`logreg`, `deepmlp`, `attn640`) and Option C Gemini runs (`pilot_<model>`, `ext_tools_numpy_<model>`), including matched-`K=2` $\Delta_s$ tables and cross-editor Pareto curves.
4. **Documentation Sync:**
   - Update `REPORT.md`: (a) tone down the headline from *"Order matters, and in one direction"* so it leads with the early-learning head start and frames the ~1-point final gap as small but consistent; (b) note that "no tools" was an interpretation of the proposal's recorded-tool requirement; (c) sync exploratory sections with the `calcdot` run and attention step-1 pilot already in `LAB_NOTEBOOK.md`; (d) add a concise exploratory subsection for `results/ext_trajectories/` and the McNemar test.
   - Log all Option A steps in `LAB_NOTEBOOK.md`.
5. **Commit** Option A code, `results/ext_trajectories/tables.md`, and doc updates cleanly.

### 1.2 Failure Handling (Option A)
- If replayed `N_G(θ0)` differs from saved `num_only` by `> 1e-5`, **STOP and diagnose** batch-order seeding before computing alignment metrics.
- Make `scripts/analyze_trajectories.py --all` resilient to partial/missing overnight folders (log a warning and analyze every completed folder rather than crashing).

---

## 2. Option B — Complexity & Interpretability Scaling Ladder

**Prep Owner:** Subagent 2 (fresh context, $0 paid Claude/Neon calls; cheap `3.8-flash` scratch smoke tests only).  
**Run Owner:** Stream 1 (Claude) for Rungs 1 & 3, and Stream 2 (Gemini) for Rung 4 (`attn640` on **`gemini-4-neon` with `editor_thinking="medium"`**).

### 2.1 Rungs, Editors & Round Budget
Using **5 seeds (`0..4`)** with trimmed round counts: **`K=3` for `llm_from_init`** (produces both `LLM only` and free `LLM→Num`) and **`K=2` for `num_to_llm`** = **25 paid rounds per rung** (primary $\Delta_s$ evaluated at matched `K=2`).

| Rung | Architecture | Params | Editor | Output Folder | Est. Cost |
|---|---|---|---|---|---|
| **Rung 1** | Logistic Regression `256→2` | 514 | Claude Opus 5.5 (`high`) | `results/ext_scale_logreg/` | ~$2.50 |
| **Rung 2** | Current MLP `256→16→2` | 4,146 | Claude Opus 5.5 (`high`) | Reuse `results/main/` (rounds 2 & 3) | **$0** |
| **Rung 3** | Deeper MLP `256→16→16→2` | 4,418 | Claude Opus 5.5 (`high`) | `results/ext_scale_deepmlp/` | ~$6.50 |
| **Rung 4** | Attention + Embeddings `640/D8` | 5,538 | **Gemini 4 Neon (`medium`)** | `results/ext_scale_attn640_gemini-4-neon/` | ~$10–$14 |
| **Rung 5 (Deferred)** | Wider MLP `256→64→2` | 16,578 | Claude Opus 5.5 (`high`) | `results/ext_scale_widemlp/` | ~$22.50 (commented out in overnight script) |

**Total active Option B overnight spend:** **~$9.00** (Claude, 50 rounds) + **~$10–$14** (Gemini 4 Neon `medium`, 25 rounds).

### 2.2 Exact Code Changes (Subagent 2)
1. **Generalize `src/model.py`:** Add clean constructors for `logreg` (`256→2`) and `deepmlp` (`256→16→16→2`, ReLU) while keeping the default `256→16→2` MLP byte-identical for backward compatibility.
2. **Generalize `src/editor.py` & `scripts/run_editing.py`:**
   - Support `--arch {mlp,logreg,deepmlp,attn640}`, per-trajectory round counts (`--k-init 3 --k-post 2`, defaulting to existing `K` when omitted), and `--max-tool-calls`.
   - Add an architecture-specific description block to the prompt for each rung.
   - For **`attn640`** (`src/attn_model.py`, 640-word vocab, $D=8$):
     - Print token embedding rows `E` labeled with their exact token strings, plus `pos_emb`, `W_Q`, `W_K`, `W_V`, `b1`, `W2`, `b2` to 3 decimals.
     - Explicitly note in the prompt that at $\theta_0$ the editor is free to assign its own semantic roles to the 8 embedding dimensions.
     - Add **batch token-row edit ops** to the patch grammar (e.g., `{"op": "set"|"add"|"scale", "tensor": "E", "tokens": ["good", "great", ...], "dim": 0, "value": 1.0}`) so the editor can edit sentiment/negation word lists without emitting 150 separate JSON ops or hitting OOV failures.
   - Preserve byte-identical prompts for the default `mlp` no-tools path (add a quick unit check).
3. **Free AdamW LR Pilots (dev only, seeds 100–102):**
   - Run AdamW sweep (`lr ∈ {3e-4, 1e-3, 3e-3, 1e-2}`, `wd ∈ {0, 0.01}`, `G=1000`) for `logreg` and `deepmlp`; save to `results/ext_scale_logreg/adamw_sweep.json` and `results/ext_scale_deepmlp/adamw_sweep.json`.
   - For `attn640`, reuse the best dev config already found in `logs/pilot_attn_v*.log` (log the exact chosen `lr`, `wd`, `G` in `LAB_NOTEBOOK.md`).
4. **Scratch Smoke Tests (mandatory before overnight run):**
   - Run 1 round (`K=1`, `seed=100`, `llm_from_init`, no tools) for each of `logreg`, `deepmlp`, and `attn640` in `/tmp/wsp_smoke_scale/` using `--editor gemini --editor-model gemini-3.8-flash --editor-thinking low`.
   - Verify: prompt builds without error, JSON patch parses and applies cleanly (including batch `tokens` op on `attn640`), feedback CE recomputes, and checkpoint saves/resumes cleanly.
   - Delete `/tmp/wsp_smoke_scale/` after logging pass/fail in the summary.
5. **Commit** all generalized harness code and free lr pilot results.

### 2.3 Evaluation Metrics (Morning Analysis)
Per rung: `LLM only` gain over $\theta_0$, dev accuracy at AdamW step 100, final `LLM→Num` vs `Num only` gap (at matched `K=2` and extended `K=3`), `Num→LLM` repair (feedback vs. dev/test), H3 retention, invalid/rejected patch rate, cost/tokens per round, and **negation-slice accuracy** (`n=200` dev negation sentences) on Rung 4 (`attn640`). Note explicitly in write-ups that Rung 1 (`logreg`) is convex with L2 decay, Rung 4 switches editor to `gemini-4-neon (medium)` and input representation to token sequences, and prompt length scales with parameter count.

---

## 3. Option C — Cross-Editor Benchmark (Gemini 4 vs. Claude Opus 5.5)

**Calibration Owner:** Subagent 3 (fresh context, ~$0.50–$0.75).  
**Run Owner:** Stream 2 of `scripts/run_overnight.sh` (unattended, after user approval).

### 3.1 Stage 1: Calibration Check in Scratch (Subagent 3)
Run two 1-round calls in `/tmp/wsp_smoke_cal/` (`seed=100`, `llm_from_init`, `K=1`, `tools=None`) via `run_trajectory`:
1. `gemini-4-hydrogen` with `editor_thinking="high"` (Standard API: $1.50/1M input, $0.075/1M cached input, $7.50/1M output incl. thinking)
2. `gemini-4-neon` with `editor_thinking="medium"` (Standard API: $3.00/1M input, $0.15/1M cached input, $15.00/1M output incl. thinking)

Print a table comparing both against `GEMINI.md` smoke tests (`neon high`, `3.8-flash high`): status, feedback CE before → after, dev acc, wall time (s), input/cached/output/thinking tokens, and estimated USD cost.

### 3.2 Stage 2: Overnight Pilot Runs (Stream 2 of `run_overnight.sh`)
- **Seeds:** Pilot seeds `100, 101, 102` (comparable to Claude's saved pilot and `ext_tools` checkpoints at matched rounds `K=2` / `K=3` and iso-cost slices).
- **Rounds:** `K=3` (`llm_from_init`) + `K=2` (`num_to_llm`) = **15 rounds per mode**.
- **Modes:**
  1. No tools → `results/pilot_<model>/` (15 rounds)
  2. `numpy` tool → `results/ext_tools_numpy_<model>/` (15 rounds, with **tool-call cap tightened to 8 calls/round** via `--max-tool-calls 8` so Gemini does not burn 30 turns/round like `3.8-flash` did; log this deviation in `LAB_NOTEBOOK.md`).
- **Model selection:** Default to the Stage 1 winner (`gemini-4-hydrogen --editor-thinking high` if CE ≤ 0.615 and cost < $0.25/round; otherwise `gemini-4-neon --editor-thinking medium`). Projected cost: **~$6–$10** (Hydrogen) or **~$12–$18** (Neon medium) for all 30 rounds.

### 3.3 Stage 3: Morning Verification ($0)
- Update `scripts/analyze.py` and `scripts/analyze_tools.py` to recognize `_<model>` folders and compare against Claude's saved round-2 / round-3 checkpoints and iso-cost slices.
- Adapt and run `gemini/verification/verify_gemini.py` on every finished Gemini folder (including `results/ext_scale_attn640_gemini-4-neon/`).
- Manually inspect all `AUDIT_RE` flagged `numpy` calls and log findings in `LAB_NOTEBOOK.md`.

---

## 4. Overnight Orchestration, Throttling & Failure-Recovery Protocol

### 4.1 Why Antigravity Does NOT Stay Running Overnight
- **Phase 1 (Prep):** Antigravity `/run-workflow` spawns Subagents 1 → 2 → 3 **strictly sequentially** (fresh context per subagent, zero `/swarm` parallelism, zero git conflicts, zero context overflow). Subagent 3 writes `scripts/run_overnight.sh` and **stops**.
- **Phase 2 (Overnight Compute + Post-Run Part A):** User reviews Subagent 3's cost table and launches `scripts/run_overnight.sh` from a **plain macOS terminal** (outside Antigravity's network sandbox and permission popups) under `caffeinate -i`:
  ```bash
  caffeinate -i bash scripts/run_overnight.sh > logs/overnight_$(date +%Y%m%d).log 2>&1 &
  ```

### 4.2 Concurrency & Throttling Architecture (`scripts/run_overnight.sh`)
`scripts/run_overnight.sh` runs **two independent provider streams in parallel** (separate API quotas), waits for both to finish, and then **automatically re-runs Part A (`scripts/analyze_trajectories.py --all`)**:

- **Stream 1 (Claude Opus 5.5 — Option B Rungs 1 & 3):**
  - Runs Rung 1 (`logreg`) → Rung 3 (`deepmlp`) sequentially (50 Claude rounds total).
  - Inside each rung, cap concurrency to **max 2 trajectories at a time** (never 6–10, which triggered Claude's usage-limit reset in the main study).
  - Logs to `logs/overnight_claude.log`.
- **Stream 2 (Gemini 4 — Option C + Option B Rung 4 `attn640`):**
  - Runs **strictly sequentially (concurrency = 1)** to avoid Gemini HTTP 429 bursts and keep cached-input hit rates high:
    1. Option C `no tools` (pilot seeds 100 → 101 → 102, 15 rounds)
    2. Option C `numpy` (`--max-tool-calls 8`, pilot seeds 100 → 101 → 102, 15 rounds)
    3. Option B **Rung 4 `attn640`** on **`gemini-4-neon` (`--editor-thinking medium`)** (seeds 0 → 1 → 2 → 3 → 4, `K=3`/`K=2`, 25 rounds → `results/ext_scale_attn640_gemini-4-neon/`)
  - Logs to `logs/overnight_gemini.log`.
- **Final Step (After `wait` for both streams — $0):**
  - Re-run `.venv/bin/python scripts/analyze_trajectories.py --all` so Part A's trajectory, alignment, budget, and matched-`K=2` tables are automatically refreshed across `results/main/`, all Option B rungs, and all Option C Gemini runs. Logs to `logs/overnight_post_partA.log`.

### 4.3 Explicit Failure-Mode Handling
| Failure Mode | Built-in / Scripted Recovery |
|---|---|
| **Claude usage-limit hit** | `src/editor.py` sleeps and retries every 15 min (up to 6 h). In-flight rounds are not saved and are cleanly reissued without consuming a round. Never delete folders; if a sleeping runner stalls past reset, `kill` and re-run `scripts/run_overnight.sh` to resume. |
| **Gemini HTTP 429 / 503** | `call_editor_gemini` backs off 60 s without consuming a retry attempt. |
| **Gemini transient API / timeout error** | Retried up to 5 times, clearing that round's tool log and restarting the round cleanly without consuming a round. |
| **Invalid / rejected patch** | Logged to `roundNN.json` and consumes the round per protocol; error message is shown in the next round's one-line history. |
| **Runaway Gemini tool loop** | Hard-capped at `--max-tool-calls 8` (and hard-stopped at 40 turns in `src/editor.py`). |
| **Hard token truncation** | **Do NOT set a low `maxOutputTokens` cap** (it truncates thinking + JSON mid-thought and wastes rounds). Control cost via `thinkingLevel` (`medium`/`high`) and `--max-tool-calls`. |
| **Mac sleep / terminal disconnect** | Launch with `caffeinate -i ... &` (or inside `tmux`). |
| **Partial crash overnight** | `scripts/run_overnight.sh` MUST be **100% idempotent**: re-running it skips completed rounds/trajectories and resumes only unfinished rounds. Use `set -uo pipefail` (NOT `set -e` at the top level of the master script) so a failure in one rung/stream logs an error and does not kill the other provider stream or skip the final Part A re-run. |
| **Budget runaway guard** | `scripts/run_overnight.sh` prints a projected cost header and checks a `MAX_CLAUDE_ROUNDS=50` / `MAX_GEMINI_ROUNDS=55` sanity guard before launching. |