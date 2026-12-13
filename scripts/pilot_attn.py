"""Attention extension, step 1 (no editor, dev only): is the attention classifier a sensible target?

Same pool, same AdamW protocol (batch 64, fresh optimizer, seeded batch order), pilot seeds
100-102, lr x wd grid as in the MLP pilot. Compared with (a) the bag-of-words MLP at the frozen
setting and (b) the same model with the attention path removed (mean of word vectors only).
Also reports accuracy on dev sentences that contain a negation word.

usage: python scripts/pilot_attn.py [--vocab N] [--dim D]   (defaults: 248 feature words, D=16)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import attn_model as A  # noqa: E402
from src import data  # noqa: E402
from src.model import evaluate as mlp_eval  # noqa: E402
from src.model import init_params, train_adamw  # noqa: E402

SEEDS = [100, 101, 102]
STEPS = [0, 100, 250, 500, 1000, 2000, 3000, 4000]
GRID = [(lr, wd) for lr in (3e-4, 1e-3, 3e-3) for wd in (0.0, 0.01)]
NEG = {"not", "n't", "no", "never", "nothing", "none", "without", "nor", "neither", "nobody", "hardly", "barely"}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=0)
    ap.add_argument("--dim", type=int, default=A.D)
    a = ap.parse_args()
    d = data.load()
    vocab = A.build_vocab(d["features"], d["pool_text"], a.vocab)
    Xp, Mp = A.encode(d["pool_text"], vocab)
    Xd, Md = A.encode(d["dev_text"], vocab)
    yp, yd = d["y_pool"], d["y_dev"]
    neg_dev = np.array([any(t in NEG for t in data.analyzer(s)) for s in d["dev_text"]])
    unk = vocab.index("[UNK]")
    info = {"vocab_size": len(vocab), "L_MAX": A.L_MAX,
            "params_attention": A.n_params(A.init_model(0, len(vocab), True, a.dim)),
            "params_no_attention": A.n_params(A.init_model(0, len(vocab), False, a.dim)),
            "mean_tokens_pool": float(Mp.sum(1).mean()),
            "unk_share_pool": float(((Xp == unk) & Mp).sum() / Mp.sum()),
            "truncated_pool": int(sum(len([t for t in data.analyzer(s) if " " not in t]) > A.L_MAX
                                      for s in d["pool_text"])),
            "dev_negation_sentences": int(neg_dev.sum())}
    print(json.dumps(info, indent=1), flush=True)

    info.update({"vocab_arg": a.vocab, "dim": a.dim})
    res = {"info": info, "runs": []}
    for use_att in (True, False):
        for lr, wd in GRID:
            for s in SEEDS:
                m = A.init_model(s, len(vocab), use_att, a.dim)
                fn = lambda mm: A.evaluate(mm, Xd, Md, yd)  # noqa: E731
                m, log = A.train_model(m, s, Xp, Mp, yp, max(STEPS), lr, wd, eval_fn=fn, eval_steps=STEPS)
                z = A.evaluate(m, Xd[neg_dev], Md[neg_dev], yd[neg_dev])
                res["runs"].append({"attention": use_att, "lr": lr, "wd": wd, "seed": s,
                                    "curve": [(st, r["acc"], r["ce"]) for st, r in log["curve"]],
                                    "neg_dev_acc_at_end": z["acc"]})
            accs = {st: np.mean([dict((c[0], c[1]) for c in r["curve"])[st] for r in res["runs"][-3:]])
                    for st in STEPS}
            neg = np.mean([r["neg_dev_acc_at_end"] for r in res["runs"][-3:]])
            print(f"attention={use_att} lr={lr} wd={wd}: dev acc " +
                  " ".join(f"{st}:{x:.3f}" for st, x in accs.items()) + f" | negation-dev@4000 {neg:.3f}", flush=True)
    # reference: bag-of-words MLP at the frozen setting, with the same step grid
    P = json.load(open(ROOT / "protocol.json"))
    ref = []
    for s in SEEDS:
        fn = lambda p: {"acc": mlp_eval(p, d["X_dev"], yd)["acc"]}  # noqa: E731
        p, log = train_adamw(init_params(s), d["X_pool"], yp, max(STEPS), P["lr"], P["wd"], s, eval_fn=fn, eval_steps=STEPS)
        negacc = mlp_eval(p, d["X_dev"][neg_dev], yd[neg_dev])["acc"]
        ref.append({"curve": [(st, r["acc"]) for st, r in log["curve"]], "neg_dev_acc_at_end": negacc})
    res["mlp_reference"] = ref
    print("MLP (lr 3e-4, wd 0.01): dev acc " + " ".join(
        f"{st}:{np.mean([dict(r['curve'])[st] for r in ref]):.3f}" for st in STEPS)
        + f" | negation-dev@4000 {np.mean([r['neg_dev_acc_at_end'] for r in ref]):.3f}", flush=True)
    out = ROOT / "results/ext_attention"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"pilot_training_v{len(vocab) - 1}_d{a.dim}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
