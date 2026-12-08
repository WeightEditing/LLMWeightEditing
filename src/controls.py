"""Non-LLM, forward-only control: random sparse perturbation (proposal Sec. 6).

Same candidate-evaluation budget (K candidates) and the same acceptance rule as LLM editing:
each round draws one candidate = current params + Gaussian noise (std sigma) on a random sparse
subset of coordinates (fraction `frac` of all 4,146 params), evaluates it once on the feedback
set, and keeps it only if feedback cross-entropy strictly decreases. This is NOT MeZO.
"""
from __future__ import annotations

import numpy as np

from .model import PARAM_NAMES, copy_params, evaluate

FRAC = 0.01  # ~41 coordinates per candidate


def flat(p):
    return np.concatenate([p[k].ravel() for k in PARAM_NAMES])


def unflat(v, like):
    out, i = {}, 0
    for k in PARAM_NAMES:
        n = like[k].size
        out[k] = v[i:i + n].reshape(like[k].shape).astype(np.float32)
        i += n
    return out


def random_sparse_search(p_start: dict, Xf, yf, K: int, sigma: float, seed: int,
                         frac: float = FRAC) -> tuple[dict, list[dict]]:
    rng = np.random.default_rng(20_000 + seed)
    p = copy_params(p_start)
    cur = evaluate(p, Xf, yf)["ce"]
    log = []
    for k in range(1, K + 1):
        v = flat(p)
        idx = rng.choice(v.size, max(1, int(round(frac * v.size))), replace=False)
        v = v.copy()
        v[idx] += rng.normal(0.0, sigma, idx.size)
        cand = unflat(v, p)
        ce = evaluate(cand, Xf, yf)["ce"]
        acc = ce < cur
        log.append({"round": k, "ce_before": cur, "ce_candidate": ce, "accepted": bool(acc)})
        if acc:
            p, cur = cand, ce
    return p, log
