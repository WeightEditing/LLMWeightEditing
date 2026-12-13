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
