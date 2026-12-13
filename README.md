# Combining LLM Weight Editing with Gradient Training for NLP

Implementation of the project proposal `nlpss_proposal__1_.pdf` (A. Li, M. Zhernevskii, JHU).
Question: **when do LLM-directed weight edits complement supervised gradient training, and does
update order matter?** Four conditions on a small SST sentiment classifier:

| Condition | Final parameters |
|---|---|
| Numerical only | N_G(θ0) |
| LLM only | T_K(θ0) |
| Numerical → LLM | T_K(N_G(θ0)) |
| LLM → numerical | N_G(T_K(θ0)) |

New agents: start with [`AGENT_BRIEF.md`](AGENT_BRIEF.md). Results: see [`REPORT.md`](REPORT.md). The experiment log, including every deviation from the
proposal, is in [`LAB_NOTEBOOK.md`](LAB_NOTEBOOK.md).

## Layout
```
data/raw/{ptb,default}/*.parquet   original SST release (HF mirror of stanfordnlp/sst)
data/processed/                     binary splits, 2048 pool, 128 feedback subset, TF-IDF features
src/data.py                         preprocessing (python -m src.data)
src/model.py                        256→16→2 MLP (4,146 params), AdamW trainer N_G
src/editor.py                       LLM editor T_K: prompt, patch language, acceptance rule, logging
src/controls.py                     random sparse-perturbation control
scripts/pilot_adamw.py              lr × wd pilot on dev
scripts/pilot_sigma.py              perturbation-scale pilot on dev
scripts/run_editing.py              runs the editor trajectories (pilot | main)
scripts/analyze.py                  builds every condition from checkpoints, computes metrics
scripts/report.py                   tables + figures for REPORT.md
protocol.json                       frozen protocol (hyperparameters, seeds, editor settings)
results/{pilot,main}/seed*/         every prompt, raw editor response, patch, outcome, checkpoint
```

## Reproduce
```
python3 -m venv .venv && .venv/bin/pip install numpy pandas pyarrow scikit-learn torch scipy matplotlib
.venv/bin/python -m src.data
.venv/bin/python scripts/pilot_adamw.py
.venv/bin/python scripts/pilot_sigma.py
.venv/bin/python scripts/run_editing.py pilot && .venv/bin/python scripts/analyze.py pilot
.venv/bin/python scripts/run_editing.py main  && .venv/bin/python scripts/analyze.py main --test
.venv/bin/python scripts/report.py
```
Editor calls go through the Claude Code CLI (`claude -p --model claude-opus-5-5 --effort high
--tools ""`), so a logged-in Claude Code install is needed. LLM outputs are not deterministic.
Re-running uses the saved rounds (trajectories are resumable) rather than calling the model again.
