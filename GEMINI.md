# CLAUDE.md

Read `AGENT_BRIEF.md` first. It is the full handoff: question, setup, results, extensions,
observed editor behaviour, plans, gotchas and user preferences.

Hard rules:
- Never add a `Co-Authored-By` trailer to commits or PRs (a hook blocks it). Commit as the user
  (repo-local git config is already set).
- The repo is public (`LLMWeightEditing` remote). Scan for secrets before pushing. Commit and
  push finished steps.
- Do not modify `protocol.json`, `results/main/` or `results/pilot/`. Put new experiments in
  new `results/ext_*` folders. Log them in `LAB_NOTEBOOK.md` and as exploratory sections of
  `REPORT.md`.
- Never delete or re-run an existing trajectory folder. Editor outputs are not reproducible, and
  the saved files are the record.
- Editor calls spend the user's limited budget (≈$200). Give a cost estimate and get approval
  before any new editor run. Training-only pilots and analysis are free.
- Report effect sizes with seed SDs. Most differences are 1–2 points, so call them hints unless
  the variance has been measured.
- Use `.venv/bin/python`.

## Gemini as the editor (added 2026-12-13)
Gemini replaces Claude as the editor for future experiments. The frozen Claude study stays as it is.

Additional rules:
- **You are the harness, never the editor.** The editor is a separate, stateless API call made by
  `src/editor.py` that sees only the prompt. Never read a prompt file and write the patch yourself.
- **Smoke and framework tests use `gemini-3.8-flash` at thinking `low`**, never Neon.
- Never print, log or commit `GEMINI_API_KEY` (it lives in `.env`, which is gitignored).

### Why the "never the editor" rule exists
An earlier Gemini agent wrote its own harness (`gemini/harness/`), read each prompt, used the
calculator through a shell command, and submitted its own patches. The numbers reproduce, but the
run is not comparable with the Claude runs:
- it kept its full memory across rounds;
- it had a shell and the repo, so the calculator-only limit was on its honour;
- nothing recorded tokens or the model;
- its summary falsely said it had read no files in `src/`.

That run is parked in `gemini/`, with the review in `gemini/REVIEW_NOTE.md`. Do not extend it or
copy it.

### How the Gemini editor works (`src/editor.py`, `call_editor_gemini`)
It mirrors the Claude path (`call_editor`), which is unchanged and still the default.

| | Claude (frozen study) | Gemini |
|---|---|---|
| Call | `claude -p`, fresh process per round, empty working folder | one stateless `generateContent` API call per round (no files, no shell) |
| Prompt | `build_prompt(...)` + `SYSTEM_PROMPT` / `SYSTEM_PROMPT_TOOLS` | identical |
| Tools | `src/tool_server.py` over MCP stdio | **the same server**, run as a subprocess and spoken to over MCP stdio by `_MCPTools` |
| Tool limits / log | 30 calls per round, `roundNN_toolcalls.jsonl` | identical (the server enforces and writes them) |
| Memory between rounds | only the one-line history in the prompt | identical |
| Acceptance | one candidate evaluation, kept only if feedback CE strictly decreases | identical (`run_trajectory`) |
| Recorded per round | model, effort, tokens, cost, wall time | model, thinking level, tokens (thinking included), wall time, turns, and `cost_usd` (see "Measuring money spent") |

Details:
- **Model and thinking:** defaults are `GEMINI_MODEL = "gemini-4-neon"` and
  `GEMINI_THINKING = "high"`, matching Claude's effort `high`.
- **Tools:** `calc`, `calcdot` and `numpy` all work unchanged. The numpy sandbox is the same as
  Claude's:
  - an isolated `python -I` in an empty folder, with a 20 s limit;
  - only `numpy` and `math` importable;
  - preloaded with the current weights, feature names and the 16 shown errors.
- **Tool loop:** the model's `functionCall` turns are echoed back **verbatim**, which keeps the
  `thoughtSignature` the API requires. Each call goes to the tool server and the result comes back
  as a `functionResponse`. After 40 turns, tool use is switched off to force a final answer.
- **Retries:** HTTP 429 or 503 waits 60 s without using an attempt. Other failures are retried up to
  5 times, each restarting the round from scratch with the tool log cleared. Retries never use up a
  round. A returned answer with a bad patch does use the round, as in the Claude runs.
- **API key:** read from the environment or from `.env`.
- **SSL:** the venv's Python has no CA store, so requests use `/etc/ssl/cert.pem`.

### Commands
```
# real runs (Neon, thinking high). Get the user's approval and give a cost estimate first.
.venv/bin/python scripts/run_editing.py pilot --editor gemini                 # no tools
.venv/bin/python scripts/run_editing.py pilot --tools calc  --editor gemini
.venv/bin/python scripts/run_editing.py pilot --tools numpy --editor gemini
# smoke tests: cheap model + low thinking
.venv/bin/python scripts/run_editing.py pilot --tools numpy --editor gemini \
    --editor-model gemini-3.8-flash --editor-thinking low --only llm_from_init
```
- **Output folders:** `results/<dir>_<model>/`, e.g. `results/pilot_gemini-4-neon/` or
  `results/ext_tools_numpy_gemini-3.8-flash/`. Claude folders are never touched.
- **Resuming:** runs resume from the last saved round.
- **Where smoke tests go:** keep them out of `results/`. Call `run_trajectory(..., editor="gemini",
  editor_model=..., editor_thinking=...)` with K = 1 and a scratch output folder.
- **Other models:** the key can see `gemini-4-{neon,hydrogen,argon,carbon}` and many Flash models.
  To list them, call `GET https://generativelanguage.googleapis.com/v1beta/models` with the
  `x-goog-api-key` header.

### Smoke-test results (2026-12-13; seed 100, round 1, from θ0)
| Model, thinking | Tools | Outcome | Wall | Output tokens |
|---|---|---|---|---|
| gemini-4-neon, high | none | accepted, CE 0.699 → 0.596 | 275 s | 45.8k (37.6k thinking) |
| gemini-3.8-flash, high | none | accepted, CE 0.699 → 0.609 | 270 s | – |
| gemini-3.8-flash, high | calc | accepted, 16 calls | 356 s | 58.4k; 847k input over 17 turns (747k cached) |
| gemini-3.8-flash, low | none | accepted, CE 0.699 → 0.697 | 41 s | 6.9k |
| gemini-3.8-flash, low | calc | invalid: named `charming`, which is not a feature | 45 s | 1.9k |
| gemini-3.8-flash, low | numpy | accepted, CE 0.699 → 0.623; used all 30 calls, the 31st was refused | 155 s | 14.4k |

### Measuring money spent
- **How it's computed:** the API returns no cost, so every response's `usageMetadata` is priced
  with `GEMINI_PRICES` in `src/editor.py`. That covers the Standard paid tier, USD per 1M tokens,
  read from https://aistudio.google.com/docs/pricing on 2026-12-13:
  - gemini-4-neon: $3.00 input, $0.15 cached, $15.00 output;
  - gemini-3.8-flash: $0.75 / $0.075 / $3.75, doubling from 2027-01-01.
  Thinking tokens bill as output.
- **What gets recorded:** `roundNN.json` `cost_usd` is the spend for the whole round, failed
  attempts included. `usage` counts only the successful attempt. The runner's log line prints the
  dollars too.
- **Totals:** `.venv/bin/python scripts/gemini_spend.py [folder ...]` (default `results/`). It
  totals spending per trajectory and re-prices older records from their tokens.
- **Not counted:** model-list or probe calls made outside the harness, and the cache-write
  surcharge on Gemini 4 models announced from 2027-01-12. Check the Google Cloud billing page for
  the real bill.
- **Smoke tests so far:** ≈ $1.72 over 7 recorded rounds. This doesn't include an interrupted Neon
  + calc round, which left no record.

### Things to watch
- **Cost:** Neon at high thinking writes about 46k output tokens per round, against about 2–4k for
  Claude. Each tool turn re-sends the whole conversation, so input grows with the number of calls.
  Gemini also uses the tools far more: Flash used 30 numpy calls in one round, against Claude's
  average of 2.4. Estimate cost with `scripts/gemini_spend.py` on smoke runs and get approval before
  spending.
- **numpy audit:** "no gradient descent, fitting or automated search" is enforced only by the
  prompt and the audit pattern `AUDIT_RE` in `scripts/analyze_tools.py`. The pattern gives false
  alarms on harmless code (`for j in range(256)` feature listings, a comment saying "gradient"),
  so read flagged calls by hand and report what you find.
- **Analysis scripts don't know the Gemini folders yet.** `scripts/analyze_tools.py` (`VARIANTS`)
  and `scripts/analyze.py` / `report.py` (folder = phase name) need the `_<model>` folders added.
  N_G(θ0) is recomputed per folder; check it is byte-identical to `results/pilot/seed*/num_only.npz`.
- **Comparability:** a Gemini run tests a different editor under the same protocol, not a re-run
  of the frozen study. The natural comparison is the pilot seeds 100–102 at K = 5 (no tools, calc,
  calcdot, numpy), on dev first, with test as exploratory.
- **Checking a finished run:** adapt `gemini/verification/verify_gemini.py`. It regenerates every
  prompt, re-applies every patch, recomputes CE and the accept decisions, and checks that the saved
  weights match.

### Status (2026-12-13)
- **Not run yet:** no real Gemini experiment has run with this harness. A suggested first step,
  once the user approves the cost: Neon on the pilot seeds, starting with the numpy tool.
- **Docs out of date:** `AGENT_BRIEF.md` and `LAB_NOTEBOOK.md` do not describe the Gemini backend
  yet. Add a notebook entry with the first real run.

### Update (2026-12-13, post-overnight & `$0` suites)
- **`GEMINI_PRICES`, `cost_usd`, and `scripts/gemini_spend.py`:** `src/editor.py` prices
  `gemini-4-neon` ($3.00 / $0.15 / $15.00), `gemini-4-hydrogen` ($1.50 / $0.075 / $7.50),
  `gemini-4-carbon` / `gemini-4-argon` ($4.00 / $0.20 / $20.00), and `gemini-3.8-flash`
  ($0.75 / $0.075 / $3.75, doubling from 2027-01-01). All 105 real rounds in `results/` have
  recorded `cost_usd` (`scripts/gemini_spend.py results/` = **$36.9361**, all `basis = recorded`).
- **`_<model>` & multi-arch analysis support implemented:** `scripts/analyze.py`,
  `scripts/analyze_tools.py` (`--all`), `scripts/analyze_trajectories.py` (`--all`), and
  `scripts/report.py` now auto-discover `_<model>` folders and support `mlp`, `logreg`, `deepmlp`,
  and `attn640`. `scripts/verify_gemini_runs.py` verifies all 5 Gemini folders (42 trajectories,
  105 rounds, `max_ce_err = 0.00e+00`, `max_adamw_diff = 0.00e+00`); `theta0.npz` and
  `num_only.npz` in both Gemini pilot folders are byte-identical to `results/pilot/`.
- **Completed experiments & suites (all documented in `REPORT.md` and `LAB_NOTEBOOK.md`):**
  - **Option C** (`pilot_gemini-4-neon`, `ext_tools_numpy_gemini-4-neon` with `--max-tool-calls 8`);
  - **Option B Rungs 1–4** (`ext_scale_logreg_gemini-4-neon`, Rung 2 `main` Claude & `pilot_gemini-4-neon`,
    `ext_scale_deepmlp_gemini-4-neon`, `ext_scale_attn640_gemini-4-neon`);
  - **Option A** (`scripts/analyze_trajectories.py --all` → `results/ext_trajectories/`);
  - **Four `$0` CPU suites + final micro-checks + 5 figures** (`ext_random_baselines`,
    `ext_attn_circuit_probe`, `ext_low_data`, `ext_optimizers`, `final_micro_checks`, `figures/ext_*.png`).
- **Optional future work:** Option D (within-seed editor sampling variance repeats from the same
  $\theta_0$; masked feature names) and Option B Rung 5 (Wide MLP `256→64→2`).

