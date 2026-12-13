Github repo link: https://github.com/WeightEditing/LLMWeightEditing

# Agent brief: LLM weight editing + gradient training (read this first)

You are joining a finished-and-extending research project. This file is the full handoff:
what the project is, what has been run, what was found, how the code works, the rules of the
repo, and what is planned next. Details live in `REPORT.md` (results), `LAB_NOTEBOOK.md`
(chronology and every deviation), `GEMINI.md` (Gemini harness handoff), `OVERNIGHT_PLAN.md`
(active multi-option plan), and `nlpss_proposal__1_.pdf` (the original proposal).

## 1. The research question
Course project (JHU NLP, A. Li and M. Zhernevskii). **When do LLM-directed weight edits complement
supervised gradient training, and does the order of updates matter?** An LLM ("editor") reads
every weight of a small sentiment classifier and writes numerical patches. Gradient training is
AdamW. On binary SST, four conditions per seed, all starting from the same random weights θ0:

| Condition | Parameters |
|---|---|
| Numerical only | N_G(θ0) = G AdamW steps |
| LLM only | T_K(θ0) = K editing rounds |
| Numerical → LLM | T_K(N_G(θ0)) |
| LLM → Numerical | N_G(T_K(θ0)) |

Hypotheses:
- **H1:** LLM-first gives a useful initialization.
- **H2:** LLM-last does targeted repair, but may introduce new errors.
- **H3:** smaller learning rates after editing preserve more of the edit but adapt more slowly.

Key quantity: Δ_s = A(T_K(N_G)) − A(N_G(T_K)), per seed (always computed at matched K and G).

## 2. Setup (frozen in `protocol.json` before any test access)
- **Data** (`src/data.py`): original SST PTB trees from the HF parquet mirror `stanfordnlp/sst`
  (the Stanford host was unreachable). Root labels 0–1 = negative, 3–4 = positive, neutral
  dropped. Binary sizes: train 6,920, dev 872, test 1,821.
  - Fixed stratified **pool of 2,048** training sentences.
  - **Feedback set of 128** inside the pool. Numerical methods also train on it.
  - **256 TF-IDF features** (248 unigrams + 8 bigrams), with stop words removed except negations.
  - Test data lives in `data/processed/test_HIDDEN.npz` and loads only with
    `data.load(include_test=True)`.
- **Target** (`src/model.py`): MLP 256→16→2 with ReLU, 4,146 parameters, PyTorch default init per
  seed.
- **AdamW:** batch 64, lr 3e-4, wd 0.01, G = 1,000, fresh optimizer every phase, batch order
  seeded by 10000+seed. Chosen in a dev-only pilot.
- **Editor** (`src/editor.py`):
  - **Frozen study & completed extensions (§§2–4b):** **Claude Opus 5.5 (`claude-opus-5-5`), effort
    high**, called via the headless CLI:
    ```
    claude -p --tools "" --strict-mcp-config --system-prompt ... --output-format json \
        --no-session-persistence
    ```
    It runs in an empty temp working directory, with no tools.
  - One fresh call per round. Continuity comes only from a one-line-per-round history written
    into the prompt.
  - The prompt holds the task, input representation, architecture and protocol, the JSON patch
    grammar (set/add/scale on W1/b1/W2/b2, by index or feature name), every weight to 3
    decimals, the feedback CE and accuracy, and up to 16 misclassified feedback sentences with
    their active features.
  - The proposal said "GPT-6 Astra"; the user switched it to Opus 5.5 for the frozen study.
  - **Future experiments use the Gemini 4 API backend** (`gemini-4-neon` at `medium`/`high` or
    `gemini-4-hydrogen` at `high`, pending calibration; `gemini-3.8-flash` at `low` for smoke
    tests) under the same stateless protocol. See §4c and §5. Claude remains the code default in
    `src/editor.py` and may still be used only if explicitly specified (e.g., dual-provider
    overnight runs).
- **Acceptance rule:** one patch and ONE candidate evaluation per round. The patch is kept only if
  feedback CE strictly decreases. Rejected or invalid patches still use the round. Usage-limit
  errors (Claude) and HTTP 429/503 retries (Gemini) wait and retry without consuming rounds.
- **Seeds:** pilot 100–102 with K=5 (dev only). Main 0–4 with K=10.
- **Controls** (`src/controls.py`, `scripts/analyze.py`):
  - random sparse perturbation (1% of parameters, σ=1.0, same acceptance rule);
  - continued AdamW for the editor's wall-clock time, capped at 50k steps;
  - learning-rate continuations at {1, 0.1, 0.01}× lr, with random-start controls.

## 3. Main results (test, 5 seeds; `REPORT.md`, `results/main/tables.md`)

| Condition | Test accuracy |
|---|---|
| Numerical only | 0.652 |
| LLM only | 0.626 |
| Num→LLM | 0.652 |
| **LLM→Num** | **0.662** |
| Perturbation control | 0.651 |
| Wall-clock AdamW control | 0.627 (overfits) |

- **Δ = −1.0 point**, negative in 5/5 seeds (p = 0.0625, the minimum possible with 5 seeds).
- **H1 supported, but small at the end.** At AdamW step 100, dev accuracy is 0.650 against 0.528.
  The final gain is only about 1 point. Honest framing: the editor's real effect is a much better
  starting point and faster early learning, not a better final model.
- **H2: the repair does not generalize.** Feedback: 44 corrected / 6 introduced. Test: 227 / 229.
  The edits overfit the 128 feedback sentences.
- **H3 supported.** Retention is 0.85 / 0.95 / 0.98 at 1× / 0.1× / 0.01× lr.
- **Variance:** across seeds, LLM-only SD is 1.37 points against 0.19 for numerical only, so most
  variance comes from editor sampling. Variance across repeated runs from the same θ0 has never
  been measured.
- **Mechanism:** in rounds 1–3 the editor rewrites two hidden units as positive/negative lexicon
  detectors. After that it makes small word re-weightings.
- **Editor outcomes:** 94 accepted / 4 rejected / 2 invalid (out-of-vocabulary feature names).
- **Cost (Claude, API-equivalent, billed against user's Claude subscription):** $22.93 main,
  $7.03 pilot, $0.27 smoke test, plus $25.35 exploratory tool runs ($8.90 calc, $8.72 numpy,
  $7.73 calcdot). Gemini testing spend so far ≈ $1.72 (real API billing; see §4c).

## 4. Extensions already run (exploratory, NOT in the frozen protocol)
**Tools** (`src/tool_server.py`, an MCP stdio server passed to `claude -p` via `--mcp-config` +
`--allowedTools mcp__ed__<tool>`; runner `scripts/run_editing.py pilot --tools calc|calcdot|numpy`;
comparison `scripts/analyze_tools.py` → `results/ext_tools/tables.md`).
- Pilot seeds 100–102, K=5, 30 rounds per editor.
- The no-tools prompt is byte-identical to the pilot's.
- Variants:
  - `calc`: one arithmetic expression per call, no variables.
  - `calcdot`: the same, plus `dot(a, b)`.
  - `numpy`: isolated `python -I` with only numpy/math importable, preloaded with the current
    weights plus the 16 shown errors.
  - All variants: 30-call cap per round, every call logged to `roundNN_toolcalls.jsonl`.
- Findings:
  - All differences are ≤ 2 points, which is within editor noise. No reliable gain.
  - The calculator is barely used (≈1 call per round). The old `calc` failed 28% of the time for
    lack of `dot`. `calcdot` had 0 errors but was still rarely used. Arithmetic is not the bottleneck.
  - With numpy, the editor tested its intended patch on the shown errors **every round** (1–3
    variants) and rescaled it. Words are chosen from knowledge; amounts are tuned by computation.
    It hints at the best LLM→Num result (dev 0.692, test 0.673), but Num→LLM still does not
    generalize.
  - Loophole: with numpy it *could* hand-code gradient descent on the 16 shown examples. That is
    forbidden only by the prompt plus an audit (no violations found).
- **Gemini 4 Neon** calc run in `gemini/`: parked and NOT comparable (the agent was not isolated).
  See `gemini/REVIEW_NOTE.md`.
  - The mechanics check out: replaying it with the repo's code reproduces every prompt, patch, CE,
    accept decision and calculator output.
  - But the Gemini agent acted as the editor itself, in one session with shell and repo access,
    and falsely claimed it had not read `src/`.
  - Seed 100, one trajectory: LLM-only dev 0.673 / test 0.661, the best LLM-only result of any
    editor, against 0.630 / 0.638 for Claude with the calculator. LLM→Num was worse: test 0.656
    against 0.676. Not replicated.

**Attention, step 1: training only** (`src/attn_model.py`, `scripts/pilot_attn.py`,
`results/ext_attention/`).
- Model: token sequence → word + position embeddings → 1 attention head with a residual →
  mean pool → ReLU → W2. Without attention it reduces to the bag-of-words MLP shape.
- The 248-word vocabulary leaves 67% of tokens [UNK]. 640 words at D=8 (5,538 params) leaves 53%.
- Best dev accuracy:

  | Setup | dev accuracy |
  |---|---|
  | MLP | 0.672 |
  | 248/D16, attention | 0.670 |
  | 248/D16, no attention | 0.674 |
  | 640/D8, attention | 0.694 |
  | 640/D8, no attention | 0.695 |

- With 2,048 sentences, gradient training learns no useful attention. Negation sentences score
  0.61–0.65 for every model. That leaves an opening for the editor to *write* attention and
  structured embeddings, such as a negation pattern. The editor side is not built yet.

## 4b. Observed editor behaviour patterns (from responses, patches and tool logs; Claude runs)
**Strategy (no tools)**
- **Round 1 = rewrite, later rounds = tweak.** From random init, the editor zeroes about 2 hidden
  units and rewrites them as positive- and negative-lexicon detectors wired to the outputs.
  Nearly all of the LLM-only gain comes in rounds 1–3 (test 0.499 → 0.574 → 0.604 → 0.632).
  Later rounds are small per-word re-weightings. All trajectories converge on this kind of
  solution.
- **Overfitting the feedback set.** After about round 3, feedback CE keeps falling while test
  plateaus or drifts down (LLM-only 0.632 → 0.626 by round 10). This is overfitting to the 128
  sentences.
- **Num→LLM fits idiosyncrasies.** On a trained model, the remaining feedback errors are
  idiosyncratic. The edits push weakly-sentimental tokens ("study", "year", "'ve seen", "comedy")
  toward the classes of a few feedback sentences. That gives a clean repair on feedback (pilot:
  0–1 errors introduced) and a net zero on dev/test.
- **Almost always "improves".** 94/100 patches were accepted. It rarely proposes a patch that
  raises feedback CE, so the acceptance filter does little work.
- **Learns from the error history.** Two round-1 patches were invalid because they named words
  that are not features ("wonderful", "portrait"). After seeing the error, it switched to integer
  indices.
- **Linear-algebra tricks.** It often edits a word's W1 column along `W2[1] − W2[0]`, the
  direction that most directly moves the output toward positive. It also tried rescaling W2 to
  sharpen confidence. These are principled moves, but not computed gradients.

**With tools (pilot seeds 100–102)**
- **Calculator (`calc` / `calcdot`):** rarely used (0.8–1.1 calls per round).
  - 54/55 calls were a shortcut: `dot(W2 diff, one word's W1 column)`, the linear push of a single
    word, ignoring the ReLU and the context.
  - Only 1 call was a real one-sentence forward pass. None evaluated a candidate across examples.
  - Before `dot` existed, it kept writing `sum([a*b for a,b in zip(...)])`, which failed (28% of
    calls).
- **numpy:** a hybrid of knowing and checking.
  - It chooses words semantically, e.g. hand-written `pos="good best great love ..."` and
    `neg="bad worst dull boring ..."` lists.
  - Then, in every round, it builds the patch in the sandbox and compares CE on the shown errors
    before and after (1 variant in 20 rounds, 2–3 in 10).
  - It resizes after seeing overshoots. Example: `'probably': -0.35` swung the word from +0.49 to
    −1.33, so it scaled down to −0.08.
  - It repeatedly tried `import json` to format the patch (blocked by the sandbox) and fell back to
    printing lists.
  - No automated search or gradient descent was observed. 3 flagged calls were per-feature
    polarity scans, so benign.
- **Tools do not reduce thinking.** Output tokens per round (pilot seeds 100–102; main study
  no-tools averaged ~1,880/round across 10 rounds):

  | Editor (pilot) | output tokens per round |
  |---|---|
  | No tools | 2,247 |
  | Calculator | ~2,700 |
  | numpy | 2,869 |

  Tools add work, and the model often skips them when arithmetic is easy. Its bottleneck is
  deciding *what* to edit, not computing.
- **Bigger edits with `calcdot` in Num→LLM** (test +188/−154, against roughly even trades for
  the other editors). That is 3 seeds; possibly noise.

**Variance and other notes**
- Accuracy right after editing does not predict accuracy after training. Example: numpy seed 100
  had the worst LLM-only result (0.615) but a better LLM→Num result than no tools (0.681 vs
  0.662). The same happens within the no-tools runs. Treat "worse then better" swings as
  plausible noise.
- Training absorbs editor variance: across seeds, SD is 1.4 points before training and about 0.3
  points after (main study, test).

## 4c. Gemini as the editor (added 2026-12-13; active editor for future experiments)
Full architecture details are in `GEMINI.md` ("Gemini as the editor"). Summary:
- **Backend:** `call_editor_gemini` in `src/editor.py`, next to the unchanged Claude `call_editor`.
  Claude is still the code default.
  - One stateless `generateContent` call per round: no files, no shell, no memory beyond the
    prompt.
  - Same prompt and system prompts as the Claude runs.
  - **The same `src/tool_server.py`**, run as a subprocess and spoken to over MCP stdio, as the
    Claude CLI does. So calc / calcdot / numpy, the default 30-call limit and
    `roundNN_toolcalls.jsonl` are identical (a tighter cap, e.g. 8 calls, may be added for future
    Gemini tool runs to prevent runaway loops; log any override in `LAB_NOTEBOOK.md`).
  - Function-call turns are echoed back verbatim, which keeps the `thoughtSignature` the API
    requires.
- **Runner:**
scripts/run_editing.py pilot|main [--tools ...] --editor gemini [--editor-model M] [--editor-thinking low|medium|high]

Results go to `results/<dir>_<model>/`, e.g. `results/pilot_gemini-4-neon/`.
- **Key:** `GEMINI_API_KEY` is in `.env`, which is gitignored and has never been committed. Never
print, log or commit it.
- **The rule: the agent is the harness, never the editor.** The parked run broke this (see §4).
- **Money:** the API returns no cost, so `cost_usd` is computed per round in `src/editor.py` as
tokens × `GEMINI_PRICES` (Standard paid tier, read 2026-12-13; supersedes `GEMINI.md`'s older
"`cost_usd` is null" note). It covers the whole round, failed attempts included.
`scripts/gemini_spend.py [folder ...]` totals spending.
- Neon (`gemini-4-neon`): $3.00 input / $0.15 cached / $15.00 output per 1M tokens.
- Hydrogen (`gemini-4-hydrogen`): $1.50 input / $0.075 cached / $7.50 output per 1M tokens.
- Flash 3.8 (`gemini-3.8-flash`): $0.75 / $0.075 / $3.75, doubling from 2027-01-01.
- This is real money on the user's API key, not the Claude subscription.
- **Smoke tests:** always use `gemini-3.8-flash` at thinking `low` (user's instruction), with
K = 1, in a scratch folder outside `results/`.
- Done so far: one Neon (`high`) round with no tools, CE 0.699 → 0.596, **$0.77, 45.8k output
  tokens (37.6k thinking), 275 s**.
- Flash rounds with calc, numpy and no tools all ran end to end: accepted, invalid
  out-of-vocabulary name, and the 30-call cap enforced.
- Total testing spend ≈ $1.72.
- **Behaviour seen so far:**
- Neon (`high`) thinks far more than Claude (≈46k output tokens / ~5 min / ~$0.77–$1.00 per
  round against 2–4k for Claude). Because of this, future Gemini runs calibrate `gemini-4-neon`
  at `medium` and `gemini-4-hydrogen` at `high` rather than defaulting everything to `neon high`.
- Flash used the full 30 numpy calls in one round, against Claude's 2.4.
- Each tool turn re-sends the whole conversation, so tool rounds cost much more input.
- **Not done:**
- `scripts/analyze_tools.py`, `analyze.py` and `report.py` do not read `_<model>` folders yet.
- `GEMINI.md` needs to be synced with the newer `GEMINI_PRICES` / `cost_usd` computation and
  `scripts/gemini_spend.py`.
- No real Gemini experiment has been run yet.

## 5. What is planned next (instructor feedback + SCALING + Gemini benchmark; budget ≈ $200)
Three coordinated tracks (full operational spec in `OVERNIGHT_PLAN.md`):

- **Option A — Free trajectory, budget, and cleanup analysis ($0; run first and re-run after
Options B & C finish):**
- Directly addresses the instructor's feedback: compare **optimization trajectories** (per-round
  LLM $\Delta \theta_k$ vs. $-\nabla \mathcal{L}_{\text{fb}}$, $-\nabla \mathcal{L}_{\text{pool}}$,
  $-\nabla \mathcal{L}_{\text{dev}}$ cosine alignment, $\|\Delta \theta\|_2$, sparsity,
  effective rank of $\Delta W_1$, lexicon-unit survival after AdamW) and **convergence under
  comparable budgets**.
- Dual-axis isocompute reporting: (1) target FLOPs / forward-example equivalents (`1×` forward,
  `3×` forward+backward, plus private `numpy` sandbox forward passes from
  `roundNN_toolcalls.jsonl`), (2) cumulative editor output+thinking tokens, (3) cumulative USD,
  and (4) wall-clock seconds, adding an **early-stopped wall-clock AdamW control** ($0).
- Run paired McNemar test on saved main test checkpoints (`LLM→Num` vs. `Num only`) and sync
  `REPORT.md` / `LAB_NOTEBOOK.md`.
- **Option B — Scaling & interpretability ladder (reduced trials: K=3 `llm_from_init` / K=2
`num_to_llm` per seed):**
- Primary paired ordering gap $\Delta_s$ is always computed at **strictly matched K=2**
  (re-running AdamW from saved `round02`, free on CPU); `round03` is reported separately on the
  `LLM only` / `LLM→Num` curve.
- **Attention rung (`640/D8`) uses `gemini-4-neon` at thinking `medium`** (writes to
  `results/ext_scale_attn640_gemini-4-neon/`) and tests direct embedding + attention circuit
  editing with batch token-row patch ops and negation-slice accuracy (n=200 dev).
- Baseline 50-round **Claude** cost reference from the earlier proposal (kept for comparison;
  with K=3/K=2 the round count is halved to 25 rounds/rung, and Gemini Neon `high` costs ~3×
  Claude per round, so re-estimate each Gemini rung from calibration + `gemini_spend.py` before
  approval):

  | Rung | Model | Params | Old Claude est. (50 rds) | Active target (25 rds, K=3/K=2) |
  |---|---|---|---|---|
  | 1 | Logistic regression 256→2 | 514 | ~$5 (~$0.10/rd) | Primary scaling rung (note: convex under L2) |
  | 2 | Current MLP | 4,146 | **$0** (reuse main) | **$0**: reuse saved main round 2/3/5 checkpoints |
  | 3 | Deeper MLP 256→16→16→2 | 4,418 | ~$13 | Isolates depth/interpretability at ~fixed params |
  | 4 | Attention 640/D8 | 5,538 | ~$25 | **`gemini-4-neon` (`medium`)** + embedding edits |
  | 5 | Wider MLP 256→64→2 | 16,578 | ~$45 (~$0.90/rd) | Optional after Rungs 1, 3, 4 |

- Optional: 256→32→2, plus repeated trajectories from the same θ0 on cheap rungs to measure
  editor variance. Keep reserve budget.
- Metrics per rung: LLM-only gain over θ0, dev accuracy at AdamW step 100, final gaps (LLM→Num
  vs. Num, and Num→LLM), retention, invalid/rejected rates, cost & tokens per round, and
  negation accuracy (attention rung).
- Confounds to state in the write-up: the prompt grows with parameter count, Rung 1 is convex
  under standard L2 decay, and the attention rung also changes the input representation.
- Implementation needed before runs: generalize the model and patch grammar to arbitrary layer
  stacks + attention/embedding tensors (with batch token-row ops), add per-rung architecture
  descriptions to prompts, run free dev lr pilots, and smoke-test 1 round per rung in scratch
  using **`gemini-3.8-flash` (`low`)** (pennies, not $3).
- **Option C — Cross-editor Gemini 4 pilot benchmark (seeds 100–102, K=3 `llm_from_init` / K=2
`num_to_llm`):**
- First run a 2-call scratch calibration (`seed=100`, `K=1`, no tools) comparing
  `gemini-4-hydrogen` (`high`) vs. `gemini-4-neon` (`medium`) to pick the cost/quality winner.
- Run no-tools then `numpy` (with a tighter tool-call cap, e.g. 8, to curb runaway tool loops)
  and compare against Claude's saved pilot rounds on **Pareto iso-cost ($0.50, $1.00) and
  iso-round (K=1..3)** curves without using `maxOutputTokens` caps.
- **Status:** Plan drafted; confirm projected API costs with the user before starting any paid
editor runs. Free prep (Option A, code generalization, AdamW lr pilots) can run immediately.
- Free option discussed: local open models (the user's Mac is an M6 with 32 GB; e.g.
gpt-oss-20b via Ollama) for extra repeats or a weak-editor comparison. Needs an
OpenAI-compatible backend. Not built, but `call_editor_gemini` is the template: a stateless call,
an MCP tool loop, and the same return dict.

## 6. Repo map and commands
src/data.py          data + TF-IDF features            src/model.py      MLP, AdamW trainer
src/editor.py        prompt, patch grammar, editor calls (Claude CLI | Gemini API), cost, resumable trajectories
src/tool_server.py   MCP tool server (calc/calcdot/numpy) src/controls.py   perturbation control
src/attn_model.py    attention classifier (training only so far)
scripts/run_editing.py pilot|main [--tools ...] [--editor gemini ...]   scripts/analyze.py pilot|main [--test]
scripts/gemini_spend.py [folder ...]   Gemini spending per trajectory
scripts/report.py    tables + figures             scripts/analyze_tools.py, pilot_attn.py, pilot_.py
results/{pilot,main,ext_tools,ext_attention}/   every prompt, response, patch, round JSON, checkpoint
logs/                run logs                     figures/   report figures
gemini/              parked, non-isolated Gemini run + REVIEW_NOTE.md + replay checks
CLAUDE.md, GEMINI.md auto-loaded agent rules (GEMINI.md holds the full Gemini handoff)

- Python: `.venv/bin/python` (numpy, pandas, pyarrow, torch, sklearn, scipy, matplotlib).
- Trajectories are resumable: re-running continues from the last saved round.
- `analyze.py --test` refuses unless the protocol status is FROZEN.

## 7. Rules of this repo (important)
- **Never add a `Co-Authored-By` trailer** to commits or PRs. A PreToolUse hook
  (`.claude/no_coauthor_hook.sh`) blocks it, and attribution is disabled in
  `.claude/settings.json`.
- Commit identity: Mikhail Zhernevskii <73651616+mishazher@users.noreply.github.com>.
- Remote: `LLMWeightEditing` → https://github.com/WeightEditing/LLMWeightEditing (**public**).
  Scan for secrets before pushing. Never print, log, or commit `.env` or `GEMINI_API_KEY`.
- **Do not touch the frozen protocol or the main results.** Put new experiments in new result
  folders. Log every step and deviation in `LAB_NOTEBOOK.md`, and put the results in `REPORT.md`
  as exploratory sections.
- Test set: the main study's test evaluation is done. Report extensions primarily on dev, with
  test marked exploratory.
- **Cost & rate-limit rules:**
  - **Gemini (active future editor):** API calls spend real money on the user's API key. Smoke
    tests always use `gemini-3.8-flash` at `low` thinking in a scratch folder. Real runs use the
    user-approved model and thinking level (e.g., `gemini-4-neon` at `medium` for Attention,
    calibrated `hydrogen`/`neon medium` for pilot/other rungs), only after a token-based cost
    estimate and explicit approval.
  - **Claude (completed runs / optional if explicitly requested):** CLI calls use the user's
    Claude usage limit; the runner waits through limit resets. Keep concurrency low (1–2
    trajectories) to avoid triggering limits.
  - Run large jobs in the background (outside IDE agent polling loops), and confirm spending
    before any new paid editor runs.
- When updating docs, merge: keep existing text and add to it. Do not rewrite other people's
  sections.
- Never paste or request the user's tokens. Git push works through the macOS keychain.
- Be honest about effect sizes: most differences after training are ~1–2 points with 3–5 seeds.
  Call them hints unless the variance has been measured.

## 8. Unfinished items (agreed or suggested, not yet done)
- **Tone down the REPORT headline.** "Order matters" overstates a ~1-point final gap. Lead with the
  early-learning effect, and call the final gap small but consistent.
- **Sync `REPORT.md` & `GEMINI.md`.** Add `calcdot` and Attention step-1 (already in
  `LAB_NOTEBOOK.md`) to `REPORT.md`, and update `GEMINI.md` to reflect `GEMINI_PRICES` /
  `cost_usd` calculation and `scripts/gemini_spend.py`.
- **Per-sentence paired test** (McNemar) of LLM→Num vs Num on test, from the saved checkpoints.
  Free.
- **Instructor trajectory & budget analysis (Option A, $0).** Compare AdamW vs. LLM update
  directions/magnitudes/sparsity/rank/lexicon survival, add dual-axis isocompute convergence
  curves + early-stopped wall-clock AdamW control, and **re-run after Options B and C complete**.
- **Update analysis scripts for `_<model>` folders.** Add Gemini folder support to
  `scripts/analyze.py`, `scripts/analyze_tools.py`, and `scripts/report.py`, and adapt
  `gemini/verification/verify_gemini.py` for finished Gemini runs.
- **Document that "no tools" was an interpretation.** The proposal only requires a *recorded*
  tool configuration, while forbidding gradients, optimizer calls and extra evaluations. Add a
  sentence to REPORT/LAB_NOTEBOOK.
- **Measure editor variance** with repeated trajectories from the same θ0. Every 1–2 point
  comparison depends on it.
- **Masked feature names × (no tools, numpy):** knowledge vs computation. This is optional in the
  proposal and not yet run.

## 9. Related work (context for design choices)
- **Takehi et al., "Sparks of Weight-Space Programming"** (blog, Nov 2026,
  rikiyat.github.io/blog/weight-space-programming/).
  - GPT-6 Astra reads, writes and repairs weights.
  - Core experiments are no-tools and single-shot. Others give Python, or a budget of 0–50
    forward passes.
  - Interpreting attention from weights failed without an attention-inspection tool.
- **Lehmann, arXiv 2611.16981:** the closest design to ours.
  - Writers ran with no tools at high effort and produced a Python `build()`/`edit()`. Up to 3
    feedback resubmissions, with the **full transcript resent** each turn (ours: summary-only
    history).
  - PPO destroyed written weights. AdamW in our study keeps about 85% of them.
  - On editing after RL, Opus 5.5 "makes small edits and never exceeds the RL actor".
  - A usage-policy classifier sometimes stopped Opus 5.5 while it was writing weights. We never
    hit this.
- A follow-up reportedly found Astra's weight-reading degrading at about 3.5k weights
  (unverified search summary). This is relevant to the scaling ladder.

## 10. Operational gotchas
- **Shell:** zsh on macOS.
  - Quote globs (`--include='*.md'`).
  - `echo` interprets `\n`, so use `printf '%s'` for JSON test payloads.
  - `sed -i ''` is the BSD form.
- **Claude CLI drift:** v2.1.339 at the main study, v2.1.346 at the tool runs. Check `claude --help`
  if flags fail.
  - `--output-format json` returns `result`, `usage`, `total_cost_usd`, `num_turns`.
  - Tools need `--mcp-config` + `--allowedTools`, or `-p` silently denies them.
- **Usage limits & retries:** rounds in flight when a limit hits are not saved and are simply
  reissued. For Claude, kill a sleeping runner after a reset and restart it (it resumes). For
  Gemini, HTTP 429/503 waits 60 s without consuming an attempt; other errors retry up to 5 times
  with the round's tool log cleared. Never delete a trajectory folder to "rerun" it: editor
  outputs are not reproducible, and the saved files ARE the record.
- **Determinism:** AdamW is deterministic per seed (N_G(θ0) is byte-identical across runs).
  `analyze*.py` re-trains LLM→Num on the fly from saved checkpoints. Only the editor is
  stochastic.
- **History was rewritten twice** (co-author removal; author email). REPORT cites the
  protocol-freeze commit as `40e7a2f`. If history is ever rewritten again, update it.
- **Permissions:** auto mode blocked writing `.git/hooks/commit-msg`. The co-author rule is
  enforced via the Claude Code hook instead. Ask the user for anything similar.
- **Gemini API:**
  - The venv's Python has no CA store, so requests use `/etc/ssl/cert.pem`.
  - `promptTokenCount` includes cached tokens. Thinking tokens bill as output.
  - Gemini 4 supports `thinkingLevel` in `{low, medium, high, xhigh}` (`minimal` and numeric
    `thinkingBudget` are rejected with HTTP 400).
  - Never use `maxOutputTokens` to throttle thinking: it caps thinking + visible output combined,
    causing truncated JSON patches that waste the round while still billing thinking tokens.
  - To list the models the key can see, call `GET .../v1beta/models` with the `x-goog-api-key`
    header.
- **Co-author hook:** it blocks any Bash command whose *text* contains the trailer phrase, even
  in a heredoc. Write such text with the file tools.
- **Prompt sizes:** about 12k tokens (current MLP). The attention rung is about 25–30k, and the
  wide MLP about 45k. Large parallel batches (6–10 trajectories) are what trigger rate/usage
  limits; keep concurrency to 1–2 trajectories per provider.

## 11. Working with this user
- Messages are short and casual. Answer directly and concisely; respect word limits when they
  are given.
- Wants honesty about noise. They will challenge claims ("isn't that just variance?"). Lead with
  effect sizes and SDs.
- Wants to understand *how* the editor works: knowing vs computing, what the tool logs actually
  show. Verify claims against the logs before stating them.
- Budget-conscious (≈$200 total). Propose costs and get a yes before editor runs. Free work
  (training pilots, analysis) can go ahead.
- Wants every finished step committed and pushed, authored by them, with no co-author trailer.
- Main interest now: **scaling** (logistic regression → MLPs → attention) plus instructor-suggested
  trajectory/isocompute analysis.
- Gemini 4 is the primary editor for future experiments (use `gemini-3.8-flash` at `low` for
  framework/smoke tests, `gemini-4-neon` at `medium` for Attention, and calibrate
  `hydrogen`/`neon medium` before full spend).
- Gets annoyed if existing content looks wiped. Merge edits into docs, and keep their text
  verbatim.

## 12. Status update (2026-12-13, post-overnight & `$0` suites)
- **`GEMINI_PRICES`, `cost_usd`, and `scripts/gemini_spend.py`:** `src/editor.py` includes
  `GEMINI_PRICES` for `gemini-4-{neon,hydrogen,carbon,argon}` and `gemini-3.8-flash` (plus
  `cost_usd` per round, failed attempts included). Total recorded Gemini spend across the 5
  overnight folders (`105` rounds) is **$36.9361** (`scripts/gemini_spend.py results/`).
- **`_<model>` & multi-arch script support (supersedes the "Not done" notes in §4c and §8):**
  - Multi-architecture support (`mlp`, `logreg`, `deepmlp`, `attn640`, incl. batch `tokens` ops
    on `E`) is live across `src/model.py`, `src/attn_model.py`, `src/editor.py`,
    `scripts/run_editing.py`, `scripts/analyze.py`, `scripts/analyze_tools.py` (`--all` discovers
    `pilot_*` and `ext_tools_*_*`), `scripts/analyze_trajectories.py` (`--all`),
    `scripts/report.py`, and `scripts/verify_gemini_runs.py` (`5/5` folders, `105/105` rounds
    verified to `0.00e+00` diff; pilot `theta0`/`num_only` byte-identical to `results/pilot/`).
- **Completed tracks (logged in `LAB_NOTEBOOK.md` and appended as exploratory sections in `REPORT.md`):**
  - **Option A** (`results/ext_trajectories/`): trajectory alignment, magnitude/rank, lexicon-unit
    survival, 4-axis budgets, early-stopped wall-clock AdamW control, and pooled McNemar tests.
  - **Option B (Rungs 1–4)** (`logreg` 514p, `mlp` 4,146p Claude `main` + Neon `pilot`, `deepmlp`
    4,418p, `attn640` 5,538p — all run on `gemini-4-neon` `medium` for Rungs 1, 2b, 3, 4 at
    `K_init=3 / K_post=2`, with primary `Δ_s` computed at strictly matched `K=2`).
  - **Option C** (`pilot_gemini-4-neon`, `ext_tools_numpy_gemini-4-neon` with `--max-tool-calls 8`,
    0 `numpy` violations, 11/15 rounds hitting the 8-call cap).
  - **Four `$0` CPU suites + final micro-checks + 5 figures (`figures/ext_*.png`):**
    1. `scripts/ext_random_baselines.py` → `results/ext_random_baselines/` (50-seed distribution,
       Best-of-50, and `Perm→Num` control);
    2. `scripts/ext_attn_circuit_probe.py` & `scripts/analyze_attn_forensics.py` →
       `results/ext_scale_attn640_gemini-4-neon/{forensics,circuit_probe}.{json,md}`;
    3. `scripts/ext_low_data.py` → `results/ext_low_data/` (nested pools `N=128..2048`);
    4. `scripts/ext_optimizers.py` → `results/ext_optimizers/` (`SGD+Mom`, `MeZO`, `Muon`, `L2-SP`);
    5. `scripts/ext_final_micro_checks.py` → `results/final_micro_checks.{json,md}` and
       `scripts/plot_extensions.py` → `figures/ext_*.png`.
- **Optional future work (not yet run):**
  - **Option D:** Repeated trajectories from the same `θ0` to measure within-seed editor sampling
    variance, and masked feature names (`knowledge` vs `computation`).
  - **Option B Rung 5:** Wide MLP (`256→64→2`, 16,578 params).
