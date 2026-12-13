Github repo link: https://github.com/WeightEditing/LLMWeightEditing

# Agent brief: LLM weight editing + gradient training (read this first)

You are joining a finished-and-extending research project. This file is the full handoff:
what the project is, what has been run, what was found, how the code works, the rules of the
repo, and what is planned next. Details live in `REPORT.md` (results), `LAB_NOTEBOOK.md`
(chronology and every deviation) and `nlpss_proposal__1_.pdf` (the original proposal).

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

Key quantity: Δ_s = A(T_K(N_G)) − A(N_G(T_K)), per seed.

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
- **Editor** (`src/editor.py`): **Claude Opus 5.5 (`claude-opus-5-5`), effort high**, called via the
  headless CLI:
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
  - The proposal said "GPT-6 Astra"; the user switched it to Opus 5.5.
- **Acceptance rule:** one patch and ONE candidate evaluation per round. The patch is kept only if
  feedback CE strictly decreases. Rejected or invalid patches still use the round. Usage-limit
  errors make the runner wait for the reset; they do not consume rounds.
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
- **Cost:** $22.93 main, $7.03 pilot (API-equivalent, billed against the user's Claude
  subscription).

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
  0.61–0.65 for every model. That leaves an opening for the editor to *write* attention, such as
  a negation pattern. The editor side is not built yet.

## 4b. Observed editor behaviour patterns (from responses, patches and tool logs)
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

**With tools**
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
- **Tools do not reduce thinking.** Output tokens per round:

  | Editor | output tokens per round |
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

## 5. What is planned next (user's direction: SCALING; budget ≈ $200 of editor usage)
Ladder (no tools; 5 seeds × 2 trajectories × K=5 = 50 rounds per rung; per-rung lr pilot, which
is free):

| Rung | Model | Params | Cost per round | Rung cost |
|---|---|---|---|---|
| 1 | Logistic regression 256→2 | 514 | ~$0.10 | ~$5 |
| 2 | Current MLP | 4,146 | n/a | **$0**: reuse round 5 of the main study |
| 3 | Deeper MLP 256→16→16→2 | 4,418 | n/a | ~$13 |
| 4 | Attention 640/D8 | 5,538 | n/a | ~$25 |
| 5 | Wider MLP 256→64→2 | 16,578 | ~$0.90 | ~$45 |

- Optional: 256→32→2 (~$20), plus ~$25 of repeated runs on the cheap rungs to measure editor
  variance.
- Keep ~$65 in reserve.
- Metrics per rung: LLM-only gain over θ0, dev accuracy at AdamW step 100, final gaps (LLM→Num vs
  Num, and Num→LLM on test), retention, invalid/rejected rates, cost per round, and negation
  accuracy (attention rung).
- Confounds to state in the write-up: the prompt grows with the parameter count, and the
  attention rung also changes the input representation.
- Implementation still needed:
  - generalize the model and the patch grammar to an arbitrary layer stack plus the attention
    tensors;
  - add an architecture description per rung to the prompt;
  - smoke-test one round per rung (~$3) before the real runs.
- Status: plan proposed, user has NOT yet approved starting. Confirm before spending.
- Free option discussed: local open models (the user's Mac is an M6 with 32 GB; e.g.
  gpt-oss-20b via Ollama) for extra repeats or a weak-editor comparison. Needs an
  OpenAI-compatible backend in `call_editor`. Not built.

## 6. Repo map and commands
```
src/data.py          data + TF-IDF features            src/model.py      MLP, AdamW trainer
src/editor.py        prompt, patch grammar, editor call, resumable trajectories (tools optional)
src/tool_server.py   MCP tool server (calc/calcdot/numpy) src/controls.py   perturbation control
src/attn_model.py    attention classifier (training only so far)
scripts/run_editing.py pilot|main [--tools ...]   scripts/analyze.py pilot|main [--test]
scripts/report.py    tables + figures             scripts/analyze_tools.py, pilot_attn.py, pilot_*.py
results/{pilot,main,ext_tools*,ext_attention}/   every prompt, response, patch, round JSON, checkpoint
logs/                run logs                     figures/   report figures
```
- Python: `.venv/bin/python` (numpy, pandas, pyarrow, torch, sklearn, scipy, matplotlib).
- Trajectories are resumable: re-running continues from the last saved round.
- `analyze.py --test` refuses unless the protocol status is FROZEN.

## 7. Rules of this repo (important)
- **Never add a `Co-Authored-By` trailer** to commits or PRs. A PreToolUse hook
  (`.claude/no_coauthor_hook.sh`) blocks it, and attribution is disabled in
  `.claude/settings.json`.
- Commit identity: Mikhail Zhernevskii <73651616+mishazher@users.noreply.github.com>.
- Remote: `LLMWeightEditing` → https://github.com/WeightEditing/LLMWeightEditing (**public**).
  Scan for secrets before pushing.
- **Do not touch the frozen protocol or the main results.** Put new experiments in new result
  folders. Log every step and deviation in `LAB_NOTEBOOK.md`, and put the results in `REPORT.md`
  as exploratory sections.
- Test set: the main study's test evaluation is done. Report extensions primarily on dev, with
  test marked exploratory.
- Editor calls use the user's Claude usage limit. The runner waits through limit resets. Run
  large jobs in the background, avoid unnecessary polling, and confirm spending with the user
  before new editor runs.
- Never paste or request the user's tokens. Git push works through the macOS keychain.
- Be honest about effect sizes: most differences after training are ~1–2 points with 3–5 seeds.
  Call them hints unless the variance has been measured.

## 8. Unfinished items (agreed or suggested, not yet done)
- **Tone down the REPORT headline.** "Order matters" overstates a ~1-point final gap. Lead with the
  early-learning effect, and call the final gap small but consistent.
- **Per-sentence paired test** (McNemar) of LLM→Num vs Num on test, from the saved checkpoints.
  Free.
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
- **Usage limits:** rounds in flight when the limit hits are not saved and are simply reissued.
  After a reset, kill a sleeping runner and restart it (it resumes). Never delete a trajectory
  folder to "rerun" it: editor outputs are not reproducible, and the saved files ARE the record.
- **Determinism:** AdamW is deterministic per seed (N_G(θ0) is byte-identical across runs).
  `analyze*.py` re-trains LLM→Num on the fly from saved checkpoints. Only the editor is
  stochastic.
- **History was rewritten twice** (co-author removal; author email). REPORT cites the
  protocol-freeze commit as `40e7a2f`. If history is ever rewritten again, update it.
- **Permissions:** auto mode blocked writing `.git/hooks/commit-msg`. The co-author rule is
  enforced via the Claude Code hook instead. Ask the user for anything similar.
- **Prompt sizes:** about 12k tokens (current MLP). The attention rung is about 25–30k, and the
  wide MLP about 45k. Large parallel batches (6–10 trajectories) are what trigger usage limits.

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
- Main interest now: **scaling** (logistic regression → MLPs → attention).
