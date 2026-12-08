"""Target classifier (256 -> 16 -> 2 MLP, ReLU, 4,146 params) and numerical training N_G.

Parameters are passed around as a dict of numpy arrays {W1 [16,256], b1 [16], W2 [2,16], b2 [2]}
(PyTorch nn.Linear layout: weight[out, in]) so that the LLM editor, the random-perturbation
control and AdamW all act on exactly the same parameters.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

D_IN, D_H, D_OUT = 256, 16, 2
PARAM_NAMES = ["W1", "b1", "W2", "b2"]
SHAPES = {"W1": (D_H, D_IN), "b1": (D_H,), "W2": (D_OUT, D_H), "b2": (D_OUT,)}
N_PARAMS = sum(int(np.prod(s)) for s in SHAPES.values())
assert N_PARAMS == 4146

torch.set_num_threads(1)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(D_IN, D_H)
        self.fc2 = nn.Linear(D_H, D_OUT)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


def init_params(seed: int) -> dict:
    """theta_0 for a seed: PyTorch default (Kaiming-uniform) init."""
    torch.manual_seed(seed)
    return get_params(MLP())


def get_params(m: MLP) -> dict:
    return {"W1": m.fc1.weight.detach().numpy().copy(), "b1": m.fc1.bias.detach().numpy().copy(),
            "W2": m.fc2.weight.detach().numpy().copy(), "b2": m.fc2.bias.detach().numpy().copy()}


def to_module(p: dict) -> MLP:
    m = MLP()
    with torch.no_grad():
        m.fc1.weight.copy_(torch.from_numpy(np.asarray(p["W1"], np.float32)))
        m.fc1.bias.copy_(torch.from_numpy(np.asarray(p["b1"], np.float32)))
        m.fc2.weight.copy_(torch.from_numpy(np.asarray(p["W2"], np.float32)))
        m.fc2.bias.copy_(torch.from_numpy(np.asarray(p["b2"], np.float32)))
    return m


def copy_params(p: dict) -> dict:
    return {k: np.array(v, dtype=np.float32, copy=True) for k, v in p.items()}


def logits(p: dict, X: np.ndarray) -> np.ndarray:
    h = np.maximum(X @ p["W1"].T + p["b1"], 0.0)
    return h @ p["W2"].T + p["b2"]


def evaluate(p: dict, X: np.ndarray, y: np.ndarray) -> dict:
    z = logits(p, X).astype(np.float64)
    z = z - z.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    pred = logp.argmax(1)
    return {
        "acc": float((pred == y).mean()),
        "f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "ce": float(-logp[np.arange(len(y)), y].mean()),
        "pred": pred,
        "p_pos": np.exp(logp[:, 1]),
    }


def metrics(p, X, y) -> dict:
    r = evaluate(p, X, y)
    return {k: r[k] for k in ("acc", "f1", "ce")}


def train_adamw(p0: dict, X: np.ndarray, y: np.ndarray, G: int, lr: float, wd: float,
                seed: int, batch_size: int = 64, eval_fn=None, eval_steps=(),
                time_budget_s: float | None = None) -> tuple[dict, dict]:
    """N_G: G AdamW steps of mini-batch cross-entropy from p0, FRESH optimizer state.

    Batches: shuffled epochs from a seeded generator (the order depends only on `seed`,
    so all conditions of a seed see the same batch sequence).
    If time_budget_s is given, stops early when wall time exceeds it (matched wall-clock control).
    Returns (params, log) where log has eval curve and counts.
    """
    m = to_module(p0)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.int64))
    g = torch.Generator().manual_seed(10_000 + seed)
    n = len(y)
    perm, pos = torch.randperm(n, generator=g), 0
    curve, eval_steps = [], set(eval_steps)
    if eval_fn is not None and 0 in eval_steps:
        curve.append((0, eval_fn(get_params(m))))
    t0, steps = time.perf_counter(), 0
    for step in range(1, G + 1):
        if pos + batch_size > n:
            perm, pos = torch.randperm(n, generator=g), 0
        idx = perm[pos:pos + batch_size]
        pos += batch_size
        loss = F.cross_entropy(m(Xt[idx]), yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        steps = step
        if eval_fn is not None and step in eval_steps:
            curve.append((step, eval_fn(get_params(m))))
        if time_budget_s is not None and time.perf_counter() - t0 >= time_budget_s:
            break
    return get_params(m), {"steps": steps, "backward_steps": steps,
                           "forward_examples": steps * batch_size,
                           "wall_s": time.perf_counter() - t0, "curve": curve}
