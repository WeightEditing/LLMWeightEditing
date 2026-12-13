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

ATTN640_V = 641
ATTN640_D = 8
ATTN640_L_MAX = 24

ARCH_SHAPES: dict[str, dict[str, tuple[int, ...]]] = {
    "mlp": SHAPES,
    "logreg": {"W1": (D_OUT, D_IN), "b1": (D_OUT,)},
    "deepmlp": {
        "W1": (D_H, D_IN), "b1": (D_H,),
        "W2": (D_H, D_H), "b2": (D_H,),
        "W3": (D_OUT, D_H), "b3": (D_OUT,),
    },
    "attn640": {
        "E": (ATTN640_V, ATTN640_D),
        "pos_emb": (ATTN640_L_MAX, ATTN640_D),
        "W_Q": (ATTN640_D, ATTN640_D),
        "W_K": (ATTN640_D, ATTN640_D),
        "W_V": (ATTN640_D, ATTN640_D),
        "b1": (ATTN640_D,),
        "W2": (D_OUT, ATTN640_D),
        "b2": (D_OUT,),
    },
}
ARCHES = tuple(ARCH_SHAPES.keys())
assert sum(int(np.prod(s)) for s in ARCH_SHAPES["logreg"].values()) == 514
assert sum(int(np.prod(s)) for s in ARCH_SHAPES["deepmlp"].values()) == 4418
assert sum(int(np.prod(s)) for s in ARCH_SHAPES["attn640"].values()) == 5538

# Per-arch AdamW defaults (lr, wd, G, batch_size). Updated from dev pilots.
ARCH_HPARAMS: dict[str, dict[str, float | int]] = {
    "mlp": {"lr": 3e-4, "wd": 0.01, "G": 1000, "batch_size": 64},
    "logreg": {"lr": 1e-3, "wd": 0.0, "G": 1000, "batch_size": 64},
    "deepmlp": {"lr": 3e-4, "wd": 0.01, "G": 1000, "batch_size": 64},
    "attn640": {"lr": 3e-4, "wd": 0.0, "G": 1000, "batch_size": 64},
}

torch.set_num_threads(1)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(D_IN, D_H)
        self.fc2 = nn.Linear(D_H, D_OUT)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


class LogReg(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(D_IN, D_OUT)

    def forward(self, x):
        return self.fc1(x)


class DeepMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(D_IN, D_H)
        self.fc2 = nn.Linear(D_H, D_H)
        self.fc3 = nn.Linear(D_H, D_OUT)

    def forward(self, x):
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))


def shapes_for_arch(arch: str) -> dict[str, tuple[int, ...]]:
    if arch not in ARCH_SHAPES:
        raise ValueError(f"unknown arch {arch!r}; expected one of {ARCHES}")
    return ARCH_SHAPES[arch]


def infer_arch(p: dict) -> str:
    if "E" in p:
        return "attn640"
    if "W3" in p:
        return "deepmlp"
    if "W2" in p:
        return "mlp"
    return "logreg"


def model_for_arch(arch: str, seed: int | None = None) -> nn.Module:
    if seed is not None:
        torch.manual_seed(seed)
    if arch == "mlp":
        return MLP()
    if arch == "logreg":
        return LogReg()
    if arch == "deepmlp":
        return DeepMLP()
    if arch == "attn640":
        from . import attn_model
        return attn_model.AttnClassifier(ATTN640_V, use_attention=True, d=ATTN640_D)
    raise ValueError(f"unknown arch {arch!r}")


def init_params(seed: int, arch: str = "mlp") -> dict:
    """theta_0 for a seed: PyTorch default init."""
    return get_params(model_for_arch(arch, seed=seed))


def get_params(m: nn.Module) -> dict:
    if isinstance(m, MLP):
        return {"W1": m.fc1.weight.detach().numpy().copy(), "b1": m.fc1.bias.detach().numpy().copy(),
                "W2": m.fc2.weight.detach().numpy().copy(), "b2": m.fc2.bias.detach().numpy().copy()}
    if isinstance(m, LogReg):
        return {"W1": m.fc1.weight.detach().numpy().copy(), "b1": m.fc1.bias.detach().numpy().copy()}
    if isinstance(m, DeepMLP):
        return {"W1": m.fc1.weight.detach().numpy().copy(), "b1": m.fc1.bias.detach().numpy().copy(),
                "W2": m.fc2.weight.detach().numpy().copy(), "b2": m.fc2.bias.detach().numpy().copy(),
                "W3": m.fc3.weight.detach().numpy().copy(), "b3": m.fc3.bias.detach().numpy().copy()}
    from . import attn_model
    if isinstance(m, attn_model.AttnClassifier):
        return attn_model.get_params(m)
    raise TypeError(f"unsupported module type {type(m)!r}")


def to_module(p: dict, arch: str | None = None) -> nn.Module:
    arch = arch or infer_arch(p)
    if arch == "attn640":
        from . import attn_model
        return attn_model.to_module(p)
    m = model_for_arch(arch)
    with torch.no_grad():
        m.fc1.weight.copy_(torch.from_numpy(np.asarray(p["W1"], np.float32)))
        m.fc1.bias.copy_(torch.from_numpy(np.asarray(p["b1"], np.float32)))
        if arch in ("mlp", "deepmlp"):
            m.fc2.weight.copy_(torch.from_numpy(np.asarray(p["W2"], np.float32)))
            m.fc2.bias.copy_(torch.from_numpy(np.asarray(p["b2"], np.float32)))
        if arch == "deepmlp":
            m.fc3.weight.copy_(torch.from_numpy(np.asarray(p["W3"], np.float32)))
            m.fc3.bias.copy_(torch.from_numpy(np.asarray(p["b3"], np.float32)))
    return m


def copy_params(p: dict) -> dict:
    return {k: np.array(v, dtype=np.float32, copy=True) for k, v in p.items()}


def logits(p: dict, X: np.ndarray, M: np.ndarray | None = None, arch: str | None = None) -> np.ndarray:
    arch = arch or infer_arch(p)
    if arch == "mlp":
        h = np.maximum(X @ p["W1"].T + p["b1"], 0.0)
        return h @ p["W2"].T + p["b2"]
    if arch == "logreg":
        return X @ p["W1"].T + p["b1"]
    if arch == "deepmlp":
        h1 = np.maximum(X @ p["W1"].T + p["b1"], 0.0)
        h2 = np.maximum(h1 @ p["W2"].T + p["b2"], 0.0)
        return h2 @ p["W3"].T + p["b3"]
    if arch == "attn640":
        if M is None:
            raise ValueError("attn640 logits requires attention mask M")
        m = to_module(p, arch="attn640")
        m.eval()
        with torch.no_grad():
            return m(torch.from_numpy(X), torch.from_numpy(M)).numpy()
    raise ValueError(f"unknown arch {arch!r}")


def evaluate(p: dict, X: np.ndarray, y: np.ndarray, M: np.ndarray | None = None, arch: str | None = None) -> dict:
    z = logits(p, X, M=M, arch=arch).astype(np.float64)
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


def metrics(p, X, y, M: np.ndarray | None = None, arch: str | None = None) -> dict:
    r = evaluate(p, X, y, M=M, arch=arch)
    return {k: r[k] for k in ("acc", "f1", "ce")}


def train_adamw(p0: dict, X: np.ndarray, y: np.ndarray, G: int, lr: float, wd: float,
                seed: int, batch_size: int = 64, eval_fn=None, eval_steps=(),
                time_budget_s: float | None = None, M: np.ndarray | None = None,
                arch: str | None = None) -> tuple[dict, dict]:
    """N_G: G AdamW steps of mini-batch cross-entropy from p0, FRESH optimizer state.

    Batches: shuffled epochs from a seeded generator (the order depends only on `seed`,
    so all conditions of a seed see the same batch sequence).
    If time_budget_s is given, stops early when wall time exceeds it (matched wall-clock control).
    Returns (params, log) where log has eval curve and counts.
    """
    arch = arch or infer_arch(p0)
    m = to_module(p0, arch=arch)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.from_numpy(X)
    Mt = torch.from_numpy(M) if M is not None else None
    yt = torch.from_numpy(y.astype(np.int64))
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
        out = m(Xt[idx], Mt[idx]) if Mt is not None else m(Xt[idx])
        loss = F.cross_entropy(out, yt[idx])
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
