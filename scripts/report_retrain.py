"""Run the same AdamW continuation on the first five feature permutations per seed.

Run after report_analysis.py and report_lexical.py. Uses only pool and development
examples. The intact comparison is the corresponding CPU replay.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.report_lexical import COHORTS, RESULTS, OUT, load, permute_checkpoint  # noqa: E402
from src import attn_model, data  # noqa: E402
from src.model import ARCH_HPARAMS, infer_arch, logits, train_adamw  # noqa: E402


@cache
def arrays(attention):
    d = data.load()
    if attention:
        vocab = attn_model.build_vocab(d["features"], d["pool_text"], n_words=640)
        train, mask = attn_model.encode(d["pool_text"], vocab)
        dev, dev_mask = attn_model.encode(d["dev_text"], vocab)
        return vocab, train, mask, d["y_pool"], dev, dev_mask, d["y_dev"]
    return None, d["X_pool"], None, d["y_pool"], d["X_dev"], None, d["y_dev"]


def continuation(task):
    cohort, seed, rng_seed, expected = task
    p = load(RESULTS / COHORTS[cohort] / f"seed{seed}/llm_from_init/round02_params.npz")
    arch = infer_arch(p)
    vocab, train, mask, y, dev, dev_mask, yd = arrays(arch == "attn640")
    params = permute_checkpoint(p, arch, np.random.default_rng(rng_seed), vocab)

    def acc(model):
        return (logits(model, dev, dev_mask, arch).argmax(axis=1) == yd).mean()

    np.testing.assert_allclose(acc(params), expected, rtol=0, atol=1e-9)
    fitted, _ = train_adamw(params, train, y, seed=seed, M=mask, arch=arch, **ARCH_HPARAMS[arch])
    return acc(fitted)


def main():
    draws = pd.read_csv(OUT / "permutations.csv").query("perm_index < 5").copy()
    assert len(draws) == 225
    tasks = draws[["cohort", "seed", "rng_seed", "shuffled_dev_acc"]].itertuples(index=False, name=None)
    with ProcessPoolExecutor(max_workers=4) as pool:
        draws["trained_dev"] = list(pool.map(continuation, tasks))
    draws.to_csv(OUT / "retrained_permutations.csv", index=False)
    seeds = draws.groupby(["cohort", "seed"], sort=False, as_index=False).trained_dev.mean()
    replay = pd.read_csv(RESULTS / "report_analysis/replay.csv").query(
        "split=='dev' and k==2 and condition=='llm_then_num'").copy()
    replay["cohort"] = replay.cohort.str.replace("_", " ").str.title()
    paired = seeds.merge(replay[["cohort", "seed", "replay"]], on=["cohort", "seed"], validate="1:1")
    assert len(paired) == 45
    paired["drop_pp"] = 100 * (paired.replay - paired.trained_dev)
    paired.to_csv(OUT / "retrained_seeds.csv", index=False)
    summary = paired.groupby("cohort", sort=False, as_index=False).agg(
        n=("seed", "size"), intact=("replay", "mean"), shuffled=("trained_dev", "mean"),
        drop_pp=("drop_pp", "mean"), sd_pp=("drop_pp", "std"))
    summary.to_csv(OUT / "retrained.csv", index=False)
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
