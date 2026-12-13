"""Attention extension: a one-head, one-layer attention classifier of comparable size.

Input: the sentence as a token sequence (same tokenizer as the bag-of-words model: lower-case,
punctuation dropped, stop words removed except negations). Vocabulary = the 248 UNIGRAM features
of the bag-of-words model (so the editor sees the same named words) + [UNK] for any other token.
Sequences are cut to L_MAX tokens; padding is masked.

  h0_t   = E[x_t] + P[t]                                  E [V, 16], P [L_MAX, 16]
  a      = softmax(h0 Wq^T (h0 Wk^T)^T / 4, masked)        Wq, Wk, Wv [16, 16]
  h1_t   = h0_t + sum_s a_ts * (Wv h0_s)                   (residual)
  m      = mean_t h1_t over real tokens
  logits = W2 ReLU(m + b1) + b2                            b1 [16], W2 [2, 16], b2 [2]

With Wv = 0 the attention path is off and the model is "mean of word vectors -> ReLU -> W2",
i.e. the same shape as the bag-of-words MLP (E plays the role of W1^T). Attention adds
order- and context-dependent effects (e.g. "not" changing the next word).
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data

D = 16
L_MAX = 24


def build_vocab(features: list[str], pool_texts: list[str] | None = None, n_words: int = 0) -> list[str]:
    """The bag-of-words unigram features first; if n_words exceeds their number, add the most
    frequent other pool unigrams (document frequency, ties alphabetical) up to n_words; then [UNK]."""
    v = [f for f in features if " " not in f]
    if pool_texts is not None and n_words > len(v):
        from collections import Counter
        df = Counter(t for s in pool_texts for t in set(data.analyzer(s)) if " " not in t)
        extra = sorted((w for w in df if w not in set(v)), key=lambda w: (-df[w], w))
        v += extra[: n_words - len(v)]
    return v + ["[UNK]"]


def encode(texts: list[str], vocab: list[str]) -> tuple[np.ndarray, np.ndarray]:
    idx = {w: i for i, w in enumerate(vocab)}
    unk = idx["[UNK]"]
    X = np.zeros((len(texts), L_MAX), np.int64)
    M = np.zeros((len(texts), L_MAX), bool)
    for n, t in enumerate(texts):
        toks = [tok for tok in data.analyzer(t) if " " not in tok][:L_MAX] or ["[UNK]"]
        X[n, :len(toks)] = [idx.get(tok, unk) for tok in toks]
        M[n, :len(toks)] = True
    return X, M


class AttnClassifier(nn.Module):
    def __init__(self, V: int, use_attention: bool = True, d: int = D):
        super().__init__()
        D = d  # noqa: N806
        self.E = nn.Parameter(torch.randn(V, D) * 0.1)
        self.P = nn.Parameter(torch.randn(L_MAX, D) * 0.1)
        self.use_attention = use_attention
        if use_attention:
            self.Wq = nn.Linear(D, D, bias=False)
            self.Wk = nn.Linear(D, D, bias=False)
            self.Wv = nn.Linear(D, D, bias=False)
        self.b1 = nn.Parameter(torch.zeros(D))
        self.out = nn.Linear(D, 2)

    def forward(self, X, M, return_attn=False):
        h = self.E[X] + self.P[: X.shape[1]]
        att = None
        if self.use_attention:
            s = self.Wq(h) @ self.Wk(h).transpose(1, 2) / h.shape[-1] ** 0.5
            s = s.masked_fill(~M[:, None, :], -1e9)
            att = s.softmax(-1)
            h = h + att @ self.Wv(h)
        Mf = M.float()[..., None]
        m = (h * Mf).sum(1) / Mf.sum(1)
        z = self.out(F.relu(m + self.b1))
        return (z, att) if return_attn else z


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def evaluate(m, X, M, y) -> dict:
    with torch.no_grad():
        z = m(torch.from_numpy(X), torch.from_numpy(M))
        logp = z.log_softmax(-1).numpy()
    pred = logp.argmax(1)
    return {"acc": float((pred == y).mean()), "ce": float(-logp[np.arange(len(y)), y].mean())}


def init_model(seed: int, V: int, use_attention: bool = True, d: int = D) -> AttnClassifier:
    torch.manual_seed(seed)
    return AttnClassifier(V, use_attention, d)


def train_model(m: nn.Module, seed: int, X, M, y, G: int, lr: float, wd: float, eval_fn=None,
                eval_steps=(), batch_size: int = 64):
    """Same protocol as the MLP: AdamW, batch 64, fresh optimizer, seeded batch order."""
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    Xt, Mt, yt = torch.from_numpy(X), torch.from_numpy(M), torch.from_numpy(y.astype(np.int64))
    g = torch.Generator().manual_seed(10_000 + seed)
    n = len(y)
    perm, pos, curve, eval_steps = torch.randperm(n, generator=g), 0, [], set(eval_steps)
    t0 = time.perf_counter()
    if eval_fn is not None and 0 in eval_steps:
        curve.append((0, eval_fn(m)))
    for step in range(1, G + 1):
        if pos + batch_size > n:
            perm, pos = torch.randperm(n, generator=g), 0
        idx = perm[pos:pos + batch_size]
        pos += batch_size
        loss = F.cross_entropy(m(Xt[idx], Mt[idx]), yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if eval_fn is not None and step in eval_steps:
            curve.append((step, eval_fn(m)))
    return m, {"curve": curve, "wall_s": time.perf_counter() - t0}
