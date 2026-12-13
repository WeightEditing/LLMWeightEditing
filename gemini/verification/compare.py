import json, sys
from pathlib import Path
import numpy as np
ROOT = Path("/Users/mishazher/Projects/NLP/FinalProject")
sys.path.insert(0, str(ROOT))
from src import data
from src.model import evaluate, metrics, train_adamw
P = json.load(open(ROOT/"protocol.json")); G, LR, WD = P["G"], P["lr"], P["wd"]
d = data.load(include_test=True)
Xp, yp, fb = d["X_pool"], d["y_pool"], d["feedback_idx"]
sp = {"feedback": (Xp[fb], yp[fb]), "dev": (d["X_dev"], d["y_dev"]), "test": (d["X_test"], d["y_test"])}
devfn = lambda p: metrics(p, d["X_dev"], d["y_dev"])
CURVE = [0, 50, 100, 200, 1000]
srcs = {"gemini_calc": ROOT/"gemini/results_calc_seed100", "claude_none": ROOT/"results/pilot",
        "claude_calc": ROOT/"results/ext_tools_calc", "claude_numpy": ROOT/"results/ext_tools_numpy"}
summ = json.load(open(ROOT/"results/ext_tools/summary.json"))
for s in [100, 101, 102]:
  for name, r in srcs.items():
    f = r/f"seed{s}/llm_from_init/round05_params.npz"
    if not f.exists(): continue
    llm = dict(np.load(f))
    l2n, cur = train_adamw(llm, Xp, yp, G, LR, WD, s, eval_fn=devfn, eval_steps=CURVE)
    row = {c: {k: evaluate(p, *sp[k]) for k in sp} for c, p in (("llm", llm), ("l2n", l2n))}
    curve = " ".join(f"{m['acc']:.3f}" for _, m in cur["curve"])
    print(f"seed{s} {name:13s} LLM-only fb {row['llm']['feedback']['acc']:.4f}/{row['llm']['feedback']['ce']:.4f} "
          f"dev {row['llm']['dev']['acc']:.4f} (ce {row['llm']['dev']['ce']:.3f}) test {row['llm']['test']['acc']:.4f} (ce {row['llm']['test']['ce']:.3f}) | "
          f"LLM->Num dev {row['l2n']['dev']['acc']:.4f} test {row['l2n']['test']['acc']:.4f} | curve {curve}")
    if name != "gemini_calc":
      v = name.split("_")[1]; m = summ["per_seed"][v][str(s)]["metrics"]
      assert abs(m["llm_only"]["dev"]["acc"] - row["llm"]["dev"]["acc"]) < 1e-9 and abs(m["llm_then_num"]["test"]["acc"] - row["l2n"]["test"]["acc"]) < 1e-9
ng = dict(np.load(ROOT/"results/pilot/seed100/num_only.npz"))
print("num_only seed100:", {k: round(evaluate(ng, *sp[k])["acc"], 4) for k in sp})
