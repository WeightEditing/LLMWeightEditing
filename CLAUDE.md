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
Gemini (`gemini-4-neon`, thinking `high`) replaces Claude as the editor for future experiments.
The frozen Claude study stays as it is, and Claude is still the code default. Full details are in
`GEMINI.md` under "Gemini as the editor": how it works, commands, smoke-test results, cost, and
gaps in the analysis scripts.

Additional rules:
- **You are the harness, never the editor.** The editor is a separate, stateless API call made by
  `src/editor.py` that sees only the prompt. Never read a prompt file and write the patch yourself.
  The Gemini run in `gemini/` broke this rule and is parked as not comparable
  (`gemini/REVIEW_NOTE.md`).
- **Smoke and framework tests use `gemini-3.8-flash` at thinking `low`**, never Neon.
- Never print, log or commit `GEMINI_API_KEY` (it lives in `.env`, which is gitignored).

Quick reference:
- **Backend:** `call_editor_gemini` in `src/editor.py`. It uses the same prompt and the same
  `src/tool_server.py` (calc / calcdot / numpy, spoken to over MCP stdio), with the same 30-call
  limit and the same `roundNN_toolcalls.jsonl` log as the Claude runs.
- **Runner:** `scripts/run_editing.py ... --editor gemini [--editor-model M] [--editor-thinking low|medium|high]`.
  Results go to `results/<dir>_<model>/`.
- **Money:** the API returns no cost, so `cost_usd` is computed as tokens × `GEMINI_PRICES` in
  `src/editor.py` (Standard paid tier, read 2026-12-13). It covers the whole round, failed attempts
  included. `.venv/bin/python scripts/gemini_spend.py [folder ...]` totals spending per trajectory.
  Update `GEMINI_PRICES` when Google changes prices.
  Neon at high thinking writes about 46k output tokens per round, against about 2–4k for Claude.
- **Analysis:** `scripts/analyze_tools.py`, `analyze.py` and `report.py` do not read the Gemini
  folders yet.
