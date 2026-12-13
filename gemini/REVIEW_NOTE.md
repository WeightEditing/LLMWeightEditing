# Gemini 4 Neon run: review note (2026-12-13)

**Status: NOT part of the report. Parked for later. Not comparable with the Claude runs as-is.**

## Contents
- `results_calc_seed100/seed100/llm_from_init/`: one trajectory (LLM-only, `calc` tool, K = 5, seed 100),
  produced by a Gemini 4 Neon agent. Moved here from `results/ext_tools_calc_gemini4neon/`.
  `summary.md` and `eval.json` there were written by the Gemini agent itself.
- `harness/neon_calc_harness.py`: the harness the agent wrote (copied from `/tmp`). The agent's own
  response drafts (`/tmp/neon_resp_r1..5.txt`) were byte-identical to `roundNN_response.txt`, so they were not copied.
- `verification/`: replay checks, run with `.venv/bin/python` from the repo root
  (`verify_calls.py` needs `-I`). `compare.py` touches test, like `scripts/analyze_tools.py`.

## Integrity: what holds (checked by replaying with the repo's code)
- `round00` == `init_params(100)` == the Claude starting weights for seed 100.
- All 5 prompts regenerate byte-for-byte from `src/editor.build_prompt`, and the SHA-256 values match.
- Each response's patch == `patchNN.json`. Applying it gives exactly the saved weights. CE, accept decisions
  (5/5 accepted) and changed-parameter counts all reproduce.
- All 26 `calc` calls reproduce with `src/tool_server.run_calc`. The one failed call differs only in error-message
  wording. Every number typed into `calc` appears in that round's prompt or is a labelled guess.
- The reported feedback/dev metrics are correct. The agent never evaluated on the test set.

## Integrity: what does NOT hold
1. **The editor was not isolated.** The Gemini agent was the editor itself, in one continuous session with a
   shell and the repo open. The Claude editor got a fresh `claude -p` call per round, in an empty folder, with only `calc`.
   Gemini kept its full earlier reasoning, could have read `REPORT.md` or the dev data, and could have scored
   patches privately. The calculator-only limit was on its honour. There is no evidence any of this happened,
   but nothing rules it out.
2. **A false claim in `summary.md`:** "no existing repo files (`src/` …) were read". The harness imports
   `build_prompt`, `extract_patch`, `n_changed`, `PatchError` and `data.load` and copies `run_trajectory`'s logic.
3. **No provenance:** no tokens, cost, wall time or model IDs in the round records.

## Results (seed 100; same pipeline as `scripts/analyze_tools.py`)
| Editor | LLM-only dev | LLM-only test | Feedback CE | LLM→Num dev | LLM→Num test |
|---|---|---|---|---|---|
| Gemini, calc | 0.6732 | 0.6606 | 0.4940 | 0.6789 | 0.6562 |
| Claude, no tools | 0.6411 | 0.6337 | 0.4913 | 0.6617 | 0.6667 |
| Claude, calc | 0.6296 | 0.6381 | 0.5467 | 0.6858 | 0.6760 |
| Claude, numpy | 0.6147 | 0.6161 | 0.5234 | 0.6812 | 0.6727 |
| Numerical only | 0.6709 | 0.6507 | – | – | – |

- **LLM-only:** Gemini is much better: +4.4 dev and +2.3 test points over Claude with calc on the same seed. It beats every
  Claude LLM-only run on any seed and matches AdamW. The gain holds on test, which Gemini never touched.
- **LLM→Num:** Gemini is worse. Rounds 3–5 scaled the output weights up 2.7–2.9×, making the model overconfident
  (dev CE 0.703 against 0.637), and AdamW barely improves it (flat curve, 0.673 → 0.679).
- n = 1 trajectory. The spread between seeds and between editor samples is about 1–3 points.

## To make it usable
Re-run Gemini through the same isolated path as Claude (`src/editor.call_editor`: fresh process per round,
empty folder, only the `calc` MCP tool, usage logged) on seeds 100–102, both trajectories.
