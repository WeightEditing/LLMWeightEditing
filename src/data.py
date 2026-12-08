"""Data preparation for the SST binary experiment (proposal Section 4).

- Original Stanford Sentiment Treebank, PTB-tree release (trainDevTestTrees_PTB),
  original train/dev/test boundaries, complete sentences only (root labels).
- Root labels 0-1 -> negative (0), 3-4 -> positive (1), 2 (neutral) excluded.
- Fixed stratified pool of 2,048 training sentences.
- TF-IDF over 256 unigram/bigram features, vocabulary + IDF fitted on the pool only,
  stop words removed EXCEPT negation words, which are retained (and forced in).
- Fixed stratified 128-sentence subset of the pool = editor feedback / scoring set.
- Test features are written to a separate file and are only loaded by
  `load(..., include_test=True)`, which the scripts call only after the protocol freeze.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ptb"
OUT = ROOT / "data" / "processed"

DATA_SEED = 0
POOL_SIZE = 2048
FEEDBACK_SIZE = 128
SMALL_POOL_SIZE = 256  # optional extension condition
N_FEATURES = 256

NEGATIONS = ["not", "no", "n't", "never", "nothing", "nor", "neither", "none",
             "nobody", "nowhere", "cannot", "without", "hardly", "barely"]
STOP = frozenset(ENGLISH_STOP_WORDS) - set(NEGATIONS)
LEAF_RE = re.compile(r"\(\d+ ([^()]+)\)")
PUNCT_RE = re.compile(r"^[\W_]+$")
PTB_UNESCAPE = {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]",
                "-LCB-": "{", "-RCB-": "}"}


def parse_tree(tree: str) -> tuple[int, list[str]]:
    root = int(re.match(r"\((\d)", tree).group(1))
    leaves = [PTB_UNESCAPE.get(t, t) for t in LEAF_RE.findall(tree)]
    return root, leaves


def analyzer(text: str) -> list[str]:
    toks = [t for t in text.lower().split()
            if not PUNCT_RE.match(t) or t == "n't"]
    toks = [t for t in toks if t not in STOP]
    return toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]


def load_split(name: str) -> pd.DataFrame:
    df = pd.read_parquet(RAW / f"{name}.parquet")
    parsed = [parse_tree(t) for t in df["ptb_tree"]]
    out = pd.DataFrame({
        "root_label": [p[0] for p in parsed],
        "text": [" ".join(p[1]) for p in parsed],
    })
    out["orig_index"] = np.arange(len(out))
    out = out[out.root_label != 2].copy()
    out["label"] = (out.root_label >= 3).astype(int)
    return out.reset_index(drop=True)


def stratified_sample(labels: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of a class-proportional sample of size n (sorted)."""
    classes, counts = np.unique(labels, return_counts=True)
    quota = np.floor(counts / counts.sum() * n).astype(int)
    for i in np.argsort(-(counts / counts.sum() * n - quota))[: n - quota.sum()]:
        quota[i] += 1
    idx = [rng.choice(np.flatnonzero(labels == c), q, replace=False)
           for c, q in zip(classes, quota)]
    return np.sort(np.concatenate(idx))


def select_vocab(pool_texts: list[str]) -> list[str]:
    df: dict[str, int] = {}
    for t in pool_texts:
        for g in set(analyzer(t)):
            df[g] = df.get(g, 0) + 1
    ranked = sorted(df, key=lambda g: (-df[g], g))
    vocab = ranked[:N_FEATURES]
    forced = [w for w in NEGATIONS if df.get(w, 0) >= 2 and w not in vocab]
    if forced:  # retain negation words: replace the lowest-ranked non-negation features
        keep = [g for g in vocab if g in NEGATIONS]
        rest = [g for g in vocab if g not in NEGATIONS]
        vocab = keep + forced + rest[: N_FEATURES - len(keep) - len(forced)]
    return sorted(vocab, key=lambda g: (-df[g], g)), df, forced


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    splits = {s: load_split(s) for s in ["train", "validation", "test"]}
    tr = splits["train"]
    rng = np.random.default_rng(DATA_SEED)
    pool_rows = stratified_sample(tr.label.values, POOL_SIZE, rng)
    pool = tr.iloc[pool_rows].reset_index(drop=True)
    fb_rows = stratified_sample(pool.label.values, FEEDBACK_SIZE, rng)
    small_rows = stratified_sample(pool.label.values, SMALL_POOL_SIZE, rng)

    vocab, df_counts, forced = select_vocab(pool.text.tolist())
    vec = TfidfVectorizer(analyzer=analyzer, vocabulary=vocab, norm="l2",
                          use_idf=True, smooth_idf=True, sublinear_tf=False)
    vec.fit(pool.text.tolist())

    def feats(texts):
        return vec.transform(texts).toarray().astype(np.float32)

    dev = splits["validation"]
    test = splits["test"]
    np.savez_compressed(
        OUT / "trainval.npz",
        X_pool=feats(pool.text), y_pool=pool.label.values,
        feedback_idx=fb_rows, small_idx=small_rows,
        X_dev=feats(dev.text), y_dev=dev.label.values,
    )
    np.savez_compressed(OUT / "test_HIDDEN.npz", X_test=feats(test.text), y_test=test.label.values)
    pool.assign(in_feedback=np.isin(np.arange(len(pool)), fb_rows)).to_csv(OUT / "pool.csv", index=False)
    dev.to_csv(OUT / "dev.csv", index=False)
    test.to_csv(OUT / "test_HIDDEN.csv", index=False)
    feature_names = vec.get_feature_names_out().tolist()
    json.dump(feature_names, open(OUT / "features.json", "w"), indent=0)

    def stats(y):
        return {"n": int(len(y)), "pos": int(y.sum()), "neg": int(len(y) - y.sum())}

    meta = {
        "source": "SST original PTB-tree release (stanfordnlp/sst 'ptb' config, HF parquet mirror)",
        "raw_sizes_incl_neutral": {s: int(len(pd.read_parquet(RAW / f"{s}.parquet")))
                                   for s in ["train", "validation", "test"]},
        "binary_train_full": stats(tr.label.values),
        "pool": stats(pool.label.values),
        "feedback": stats(pool.label.values[fb_rows]),
        "small_pool": stats(pool.label.values[small_rows]),
        "dev": stats(dev.label.values),
        "test": stats(test.label.values),
        "n_features": len(feature_names),
        "n_unigrams": sum(" " not in f for f in feature_names),
        "n_bigrams": sum(" " in f for f in feature_names),
        "negations_in_vocab": [w for w in NEGATIONS if w in feature_names],
        "negations_forced_in": forced,
        "data_seed": DATA_SEED,
        "pool_zero_feature_rows": int((feats(pool.text).sum(1) == 0).sum()),
        "dev_zero_feature_rows": int((feats(dev.text).sum(1) == 0).sum()),
    }
    json.dump(meta, open(OUT / "meta.json", "w"), indent=2)
    print(json.dumps(meta, indent=2))


def load(include_test: bool = False) -> dict:
    d = dict(np.load(OUT / "trainval.npz"))
    d["features"] = json.load(open(OUT / "features.json"))
    d["pool_text"] = pd.read_csv(OUT / "pool.csv").text.tolist()
    d["dev_text"] = pd.read_csv(OUT / "dev.csv").text.tolist()
    if include_test:
        d.update(dict(np.load(OUT / "test_HIDDEN.npz")))
    return d


if __name__ == "__main__":
    main()
