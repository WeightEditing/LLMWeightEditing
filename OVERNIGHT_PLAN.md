# Overnight Execution Specification: Options A, B, and C (Resumed from `35ce99e`)

This document is the authoritative specification for the Antigravity IDE subagents and the unattended overnight runner (`scripts/run_overnight.sh`). **Do not deviate from these specifications, folder paths, or safety rules.**

---

## Current Checkpoint (Already Completed — Do Not Repeat)
- Pending Gemini backend and planning files are already committed cleanly in **`35ce99e`** (*Add Gemini pricing/spend tracking and overnight execution plan*).
- `scripts/analyze_trajectories.py` has already been created and run on `results/main/`, generating `results/ext_trajectories/summary.json`, `tables.md`, and figures (`budget_four_axes.png`, `mcnemar_test.png`, `traj_alignment.png`, `traj_norms_rank_survival.png`).
- **Remaining:** Finish Subagent 1's `REPORT.md` / `LAB_NOTEBOOK.md` updates and Option A commit, then run Subagent 2 (Option B code prep + free lr pilots + $0 local unit tests) and Subagent 3 (write + immediately launch `scripts/run_overnight.sh`).

---

## 0. Global Invariants & Hard Guardrails (All Agents Must Obey)

1. **You are the harness, NEVER the editor.** Every editing round MUST go through the stateless `run_trajectory` / `call_editor*` harness in `src/editor.py`. Never read a prompt and write a patch yourself.
2. **Frozen study is read-only.** NEVER modify `protocol.json`, `results/main/`, or `results/pilot/`. All new outputs go into new `results/ext_*/` or `results/*_<model>/` directories.
3. **Never delete trajectory folders.** Saved per-round files ARE the experimental record. All runners are resumable; re-running continues from the last saved round.
4. **Public-repo secret hygiene.** Remote `https://github.com/WeightEditing/LLMWeightEditing` is **public**. NEVER print, log, echo, stage, or commit `.env` or `GEMINI_API_KEY`.
5. **Git commit rules.**
   - Author identity: `Mikhail Zhernevskii <73651616+mishazher@users.noreply.github.com>`
   - **NEVER** add a `Co-Authored-By` trailer.
   - Do not push until the user reviews.
6. **macOS / zsh environment.** Use `.venv/bin/python`. Quote globs (`--include='*.md'`), use `printf '%s'` instead of `echo` for JSON, use `sed -i ''` for in-place edits, and keep `/etc/ssl/cert.pem` for Gemini HTTPS requests.
7. **Isocompute & Matched-Budget Invariants.**
   - **Strict matched-$K$ ordering:** Whenever `llm_from_init` runs for `K=3` and `num_to_llm` runs for `K=2`, compute the primary paired ordering gap $\Delta_s$ strictly at **matched `K=2`** (re-running AdamW from saved `round02` for $N_G(T_2(\theta_0))$), and report `round03` separately as an extended `LLM only` / `LLM→Num` curve point.
   - **Never cap `maxOutputTokens` to throttle Gemini.** Control Gemini cost via `thinkingLevel` (`medium`) and `--max-tool-calls`, and compare editors on Pareto curves across four compute axes: (a) target FLOPs / forward-example equivalents (`1×` forward, `3×` forward+backward, plus private sandbox forward passes parsed from `roundNN_toolcalls.jsonl` for `numpy` runs), (b) cumulative editor output+thinking tokens, (c) cumulative USD (exact for Claude; computed from logged input/cached/output tokens for Gemini), and (d) wall-clock seconds.

---

## 1. Option A — Finish Doc Sync & Commit ($0)

**Owner:** Subagent 1 (finishes remaining Option A items only; **AND `scripts/analyze_trajectories.py --all` is automatically re-run at the end of `scripts/run_overnight.sh`** once Options B and C complete).

### 1.1 Remaining Deliverables (Subagent 1)
1. **Check `git status -s`:** Do **not** re-run `scripts/analyze_trajectories.py` if `results/ext_trajectories/summary.json` and `tables.md` are already intact. Verify that `scripts/analyze_trajectories.py` supports a `--all` flag that auto-discovers completed `results/main/`, `results/ext_scale_*/`, `results/pilot_*/`, and `results/ext_tools_numpy_*/` folders without crashing on missing ones (patch `--all` support cleanly if missing, without deleting existing outputs).
2. **Finish Documentation Sync** (check if partially edited and merge cleanly—never wipe existing text):
   - `REPORT.md`: tone down headline to lead with early-learning head start, document "no tools" interpretation, sync `calcdot` and attention step-1, and add the exploratory trajectory + McNemar summary from `results/ext_trajectories/tables.md`.
   - `LAB_NOTEBOOK.md`: log the Option A trajectory/McNemar analysis and doc updates.
3. **Commit** Option A code (`scripts/analyze_trajectories.py`), `results/ext_trajectories/`, `REPORT.md`, and `LAB_NOTEBOOK.md` cleanly.

---

## 2. Option B — Complexity & Interpretability Scaling Ladder

**Prep Owner:** Subagent 2 ($0, local mocked unit tests only — NO API smoke tests).  
**Run Owner:** Stream 1 (Claude Opus 5.5) for Rungs 1 & 3, and Stream 2 (`gemini-4-neon`, `medium`) for Rung 4 (`attn640`).

### 2.1 Rungs, Editors & Round Budget
Using **5 seeds (`0..4`)** with **`K=3` for `llm_from_init`** and **`K=2` for `num_to_llm`** = **25 paid rounds per rung** (primary $\Delta_s$ evaluated at matched `K=2`).

| Rung | Architecture | Params | Editor | Output Folder |
|---|---|---|---|---|
| **Rung 1** | Logistic Regression `256→2` | 514 | Claude Opus 5.5 (`high`) | `results/ext_scale_logreg/` |
| **Rung 2** | Current MLP `256→16→2` | 4,146 | Claude Opus 5.5 (`high`) | Reuse `results/main/` (rounds 2 & 3) |
| **Rung 3** | Deeper MLP `256→16→16→2` | 4,418 | Claude Opus 5.5 (`high`) | `results/ext_scale_deepmlp/` |
| **Rung 4** | Attention + Embeddings `640/D8` | 5,538 | **Gemini 4 Neon (`medium`)** | `results/ext_scale_attn640_gemini-4-neon/` |
| **Rung 5 (Deferred)** | Wider MLP `256→64→2` | 16,578 | Claude Opus 5.5 (`high`) | Commented out in `run_overnight.sh` |

### 2.2 Exact Code Changes (Subagent 2)
1. **Generalize `src/model.py`:** Add constructors for `logreg` (`256→2`) and `deepmlp` (`256→16→16→2`, ReLU) while keeping the default `256→16→2` MLP byte-identical.
2. **Generalize `src/editor.py` & `scripts/run_editing.py`:**
   - Support `--arch {mlp,logreg,deepmlp,attn640}`, `--k-init 3 --k-post 2`, and `--max-tool-calls`.
   - Add per-rung architecture description blocks to the prompt.
   - For **`attn640`** (`src/attn_model.py`, 640-word vocab, $D=8$): print labeled token embedding rows `E` plus `pos_emb`, `W_Q`, `W_K`, `W_V`, `b1`, `W2`, `b2` to 3 decimals; note that at $\theta_0$ the editor may assign semantic roles to the 8 embedding dims; add batch token-row edit ops (`{"op": "set"|"add"|"scale", "tensor": "E", "tokens": [...], "dim": 0, "value": 1.0}`).
   - Preserve byte-identical prompts for the default `mlp` no-tools path.
3. **Free AdamW LR Pilots (dev only, seeds 100–102):**
   - Run AdamW sweep (`lr ∈ {3e-4, 1e-3, 3e-3, 1e-2}`, `wd ∈ {0, 0.01}`, `G=1000`) for `logreg` and `deepmlp`; save to `results/ext_scale_logreg/adamw_sweep.json` and `results/ext_scale_deepmlp/adamw_sweep.json`.
   - For `attn640`, reuse the best dev config from `logs/pilot_attn_v*.log` and log it in `LAB_NOTEBOOK.md`.
4. **Local $0 Unit Test (no API calls):** Mock the editor response for `logreg`, `deepmlp`, and `attn640` to verify prompt construction, JSON patch parsing/application (including batch `tokens` op), CE recomputation, and checkpoint save/resume.
5. **Commit** all code and free lr pilot results.

---

## 3. Option C — Cross-Editor Benchmark (`gemini-4-neon`, `medium`)

- **Seeds:** Pilot seeds `100, 101, 102`.
- **Rounds:** `K=3` (`llm_from_init`) + `K=2` (`num_to_llm`) = **15 rounds per mode**.
- **Modes (run sequentially on Stream 2 — NO calibration detour):**
  1. No tools → `results/pilot_gemini-4-neon/` (15 rounds)
  2. `numpy` tool → `results/ext_tools_numpy_gemini-4-neon/` (15 rounds, `--max-tool-calls 8` to prevent 30-turn runaway loops; log deviation in `LAB_NOTEBOOK.md`).

---

## 4. Overnight Execution, Throttling & Failure-Recovery (`scripts/run_overnight.sh`)

Subagent 3 writes `scripts/run_overnight.sh`, commits it, and **launches it immediately in the background** via:
```bash
nohup caffeinate -i bash scripts/run_overnight.sh > logs/overnight_$(date +%Y%m%d).log 2>&1 < /dev/null &
```
Subagent 3 then verifies the PID is alive and both stream logs have started writing, and **exits immediately** so no Antigravity agent stays awake overnight.

### 4.1 Concurrency & Stream Layout
- **Stream 1 (Claude Opus 5.5 — Option B Rungs 1 & 3):** `logreg` → `deepmlp` (50 rounds total, max 2 concurrent trajectories). Logs to `logs/overnight_claude.log`.
- **Stream 2 (Gemini 4 Neon `medium` — strictly sequential, concurrency = 1):** Option C `no tools` (15 rds) → Option C `numpy` (`--max-tool-calls 8`, 15 rds) → Option B Rung 4 `attn640` (25 rds). Logs to `logs/overnight_gemini.log`.
- **Post-run Step (after `wait` for both streams):** `.venv/bin/python scripts/analyze_trajectories.py --all > logs/overnight_post_partA.log 2>&1`.

### 4.2 Failure-Mode Handling
- **Claude usage-limit hit:** `src/editor.py` sleeps/retries every 15 min (up to 6 h) without consuming rounds.
- **Gemini HTTP 429 / 503:** `call_editor_gemini` backs off 60 s without consuming an attempt; other transient errors retry up to 5 times with tool log cleared.
- **Partial crash overnight:** `scripts/run_overnight.sh` uses `set -uo pipefail` (not `set -e` at top level) so one failed step never kills the other stream or skips the final Part A re-run, and re-running the script resumes cleanly from the last saved round.