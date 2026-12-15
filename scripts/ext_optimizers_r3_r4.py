"""Cross-editor optimizer reaction suite ($0 CPU, parallel across seeds/configs).

Runs AdamW, SGD+Momentum, AdamW+L2-SP, Muon, and backprop-free MeZO (G_fwd=1k, 5k)
across all 8 matched seeds (0-7) of R3 (deepmlp) and R4 (attn640) for both Gemini 4 Neon
and GPT-6.2 Astra at K=2, plus optional R1/R2 Gemini baselines for completeness.
Records accuracy, H3 retention, and per-tensor weight-reaction diagnostics
(||Delta||_2, cosine similarity, and norm ratio between Opt(T_2) and T_2).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze import retention  # noqa: E402
from scripts.ext_random_baselines import prepare_datasets  # noqa: E402
from src import data  # noqa: E402
from src.model import ARCH_HPARAMS, evaluate, get_params, to_module  # noqa: E402

RESULTS = ROOT / "results"
OUT_DIR = RESULTS / "ext_optimizers_r3_r4"
BATCH_SIZE = 64

COHORTS = [
    ("r3_gemini", "deepmlp", "Gemini", "ext_scale_deepmlp_gemini-4-neon", list(range(8))),
    ("r3_astra", "deepmlp", "Astra", "ext_scale_deepmlp_gpt-6.2-astra_n8", list(range(8))),
    ("r4_gemini", "attn640", "Gemini", "ext_scale_attn640_gemini-4-neon", list(range(8))),
    ("r4_astra", "attn640", "Astra", "ext_scale_attn640_gpt-6.2-astra_n8", list(range(8))),
]

_GLOBAL_DS = None


def _init_worker(ds_all):
    global _GLOBAL_DS
    torch.set_num_threads(1)
    _GLOBAL_DS = ds_all


def _param_map(arch: str) -> dict[str, str]:
    if arch == "deepmlp":
        return {
            "fc1.weight": "W1", "fc1.bias": "b1",
            "fc2.weight": "W2", "fc2.bias": "b2",
            "fc3.weight": "W3", "fc3.bias": "b3",
        }
    if arch == "attn640":
        return {
            "E": "E", "P": "pos_emb",
            "Wq.weight": "W_Q", "Wk.weight": "W_K", "Wv.weight": "W_V",
            "b1": "b1", "out.weight": "W2", "out.bias": "b2",
        }
    raise ValueError(arch)


def _train_torch(p0: dict, ds: dict, arch: str, seed: int, opt_name: str, wd_base: float) -> dict:
    m = to_module(p0, arch=arch)
    named = dict(m.named_parameters())
    pmap = _param_map(arch)
    G = 1000
    lr_adam = float(ARCH_HPARAMS[arch]["lr"])

    if opt_name == "adamw":
        opts = [torch.optim.AdamW(m.parameters(), lr=lr_adam, weight_decay=wd_base)]
        lam = 0.0
    elif opt_name == "sgd_mom":
        opts = [torch.optim.SGD(m.parameters(), lr=0.03, momentum=0.9, weight_decay=wd_base)]
        lam = 0.0
    elif opt_name == "l2sp":
        opts = [torch.optim.AdamW(m.parameters(), lr=lr_adam, weight_decay=0.0)]
        anc_t = {pname: torch.from_numpy(np.asarray(p0[pkey], np.float32)) for pname, pkey in pmap.items()}
        lam = 1.0
    elif opt_name == "muon_hidden":
        if arch == "deepmlp":
            muon_names = {"fc1.weight"}
        else:
            muon_names = {"Wq.weight", "Wk.weight", "Wv.weight"}
        muon_params = [p for n, p in named.items() if n in muon_names]
        adam_params = [p for n, p in named.items() if n not in muon_names]
        opts = [
            torch.optim.Muon(muon_params, lr=0.003, weight_decay=wd_base, momentum=0.95, nesterov=True, ns_steps=5),
            torch.optim.AdamW(adam_params, lr=lr_adam, weight_decay=wd_base),
        ]
        lam = 0.0
    elif opt_name == "muon_all2d":
        if arch == "deepmlp":
            muon_names = {"fc1.weight", "fc2.weight"}
        else:
            muon_names = {"Wq.weight", "Wk.weight", "Wv.weight", "out.weight"}
        muon_params = [p for n, p in named.items() if n in muon_names]
        adam_params = [p for n, p in named.items() if n not in muon_names]
        opts = [
            torch.optim.Muon(muon_params, lr=0.003, weight_decay=wd_base, momentum=0.95, nesterov=True, ns_steps=5),
            torch.optim.AdamW(adam_params, lr=lr_adam, weight_decay=wd_base),
        ]
        lam = 0.0
    else:
        raise ValueError(opt_name)

    Xp = torch.from_numpy(ds["Xp"])
    yp = torch.from_numpy(ds["yp"].astype(np.int64))
    Mp = torch.from_numpy(ds["Mp"]) if arch == "attn640" else None

    g = torch.Generator().manual_seed(10_000 + seed)
    n = len(yp)
    perm, pos = torch.randperm(n, generator=g), 0
    for _ in range(G):
        if pos + BATCH_SIZE > n:
            perm, pos = torch.randperm(n, generator=g), 0
        idx = perm[pos:pos + BATCH_SIZE]
        pos += BATCH_SIZE
        logits = m(Xp[idx], Mp[idx]) if Mp is not None else m(Xp[idx])
        loss = F.cross_entropy(logits, yp[idx])
        for opt in opts:
            opt.zero_grad()
        loss.backward()
        for opt in opts:
            opt.step()
        if opt_name == "l2sp":
            with torch.no_grad():
                for pname, p in named.items():
                    p.add_(p - anc_t[pname], alpha=-lr_adam * lam)
    return get_params(m)


def _train_mezo(p0: dict, ds: dict, arch: str, seed: int, G_fwd: int, lr: float, eps: float = 1e-3) -> dict:
    m = to_module(p0, arch=arch)
    params = list(m.parameters())
    Xp = torch.from_numpy(ds["Xp"])
    yp = torch.from_numpy(ds["yp"].astype(np.int64))
    Mp = torch.from_numpy(ds["Mp"]) if arch == "attn640" else None

    g_batch = torch.Generator().manual_seed(10_000 + seed)
    g_z = torch.Generator().manual_seed(20_000 + seed)
    n = len(yp)
    perm, pos = torch.randperm(n, generator=g_batch), 0
    n_iters = G_fwd // 2
    with torch.no_grad():
        for _ in range(n_iters):
            if pos + BATCH_SIZE > n:
                perm, pos = torch.randperm(n, generator=g_batch), 0
            idx = perm[pos:pos + BATCH_SIZE]
            pos += BATCH_SIZE
            xb, yb = Xp[idx], yp[idx]
            mb = Mp[idx] if Mp is not None else None

            zs = [torch.randn(p.shape, generator=g_z, dtype=p.dtype) for p in params]
            for p, z in zip(params, zs):
                p.add_(z, alpha=eps)
            lp = float(F.cross_entropy(m(xb, mb) if mb is not None else m(xb), yb).item())
            for p, z in zip(params, zs):
                p.add_(z, alpha=-2.0 * eps)
            lm = float(F.cross_entropy(m(xb, mb) if mb is not None else m(xb), yb).item())
            proj = (lp - lm) / (2.0 * eps)
            for p, z in zip(params, zs):
                p.add_(z, alpha=eps - lr * proj)
    return get_params(m)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a.ravel(), b.ravel()) / (na * nb))


def _weight_reaction(before: dict, after: dict, th0: dict, arch: str) -> dict:
    keys = sorted(before.keys())
    v_b = np.concatenate([before[k].ravel() for k in keys])
    v_a = np.concatenate([after[k].ravel() for k in keys])
    per_tensor = {}
    for k in keys:
        nb = float(np.linalg.norm(before[k]))
        na = float(np.linalg.norm(after[k]))
        per_tensor[k] = {
            "cos": _cos(before[k], after[k]),
            "norm_before": nb,
            "norm_after": na,
            "norm_ratio": float(na / nb) if nb > 1e-12 else 0.0,
            "delta_l2": float(np.linalg.norm(after[k] - before[k])),
        }
    out = {
        "full_cos": _cos(v_b, v_a),
        "full_norm_before": float(np.linalg.norm(v_b)),
        "full_norm_after": float(np.linalg.norm(v_a)),
        "full_norm_ratio": float(np.linalg.norm(v_a) / (np.linalg.norm(v_b) + 1e-12)),
        "full_delta_l2": float(np.linalg.norm(v_a - v_b)),
        "per_tensor": per_tensor,
    }
    if arch == "deepmlp":
        # Split W1 rows into edited (>1e-6 from th0) vs unedited
        row_chg = np.max(np.abs(before["W1"] - th0["W1"]), axis=1) > 1e-6
        ed_cos, un_cos, ed_rat, un_rat = [], [], [], []
        for i in range(before["W1"].shape[0]):
            c = _cos(before["W1"][i], after["W1"][i])
            r = float(np.linalg.norm(after["W1"][i]) / (np.linalg.norm(before["W1"][i]) + 1e-12))
            if row_chg[i]:
                ed_cos.append(c); ed_rat.append(r)
            else:
                un_cos.append(c); un_rat.append(r)
        out["w1_n_edited_rows"] = int(row_chg.sum())
        out["w1_edited_cos"] = float(np.mean(ed_cos)) if ed_cos else None
        out["w1_edited_norm_ratio"] = float(np.mean(ed_rat)) if ed_rat else None
        out["w1_unedited_cos"] = float(np.mean(un_cos)) if un_cos else None
        out["w1_unedited_norm_ratio"] = float(np.mean(un_rat)) if un_rat else None
    return out


def _run_one(task: tuple[str, str, str, str, int, str]) -> dict:
    cohort, arch, editor, folder, seed, opt_name = task
    ds = _GLOBAL_DS[arch]
    sd = RESULTS / folder / f"seed{seed}"
    th0 = dict(np.load(sd / "theta0.npz"))
    t2 = dict(np.load(sd / "llm_from_init/round02_params.npz"))
    wd_base = float(ARCH_HPARAMS[arch]["wd"])

    def eval_all(p: dict) -> dict:
        kw_d = {"M": ds["Md"], "arch": arch} if arch == "attn640" else {"arch": arch}
        kw_t = {"M": ds["Mt"], "arch": arch} if arch == "attn640" else {"arch": arch}
        ev_d = evaluate(p, ds["Xd"], ds["yd"], **kw_d)
        ev_t = evaluate(p, ds["Xt"], ds["yt"], **kw_t)
        return {
            "dev_acc": float(ev_d["acc"]), "dev_ce": float(ev_d["ce"]), "dev_pred": ev_d["pred"],
            "test_acc": float(ev_t["acc"]), "test_ce": float(ev_t["ce"]), "test_pred": ev_t["pred"],
        }

    ev_t2 = eval_all(t2)

    if opt_name == "mezo_1k":
        p_num = _train_mezo(th0, ds, arch, seed, G_fwd=1000, lr=0.01)
        p_l2n = _train_mezo(t2, ds, arch, seed, G_fwd=1000, lr=0.01)
    elif opt_name == "mezo_5k":
        p_num = _train_mezo(th0, ds, arch, seed, G_fwd=5000, lr=0.003)
        p_l2n = _train_mezo(t2, ds, arch, seed, G_fwd=5000, lr=0.003)
    elif opt_name == "l2sp":
        p_num = _train_torch(th0, ds, arch, seed, "l2sp", wd_base)
        p_l2n = _train_torch(t2, ds, arch, seed, "l2sp", wd_base)
    else:
        p_num = _train_torch(th0, ds, arch, seed, opt_name, wd_base)
        p_l2n = _train_torch(t2, ds, arch, seed, opt_name, wd_base)

    ev_num = eval_all(p_num)
    ev_l2n = eval_all(p_l2n)

    if opt_name == "adamw":
        saved_num = dict(np.load(sd / "num_only.npz"))
        max_diff = max(float(np.abs(p_num[k] - saved_num[k]).max()) for k in p_num)
        assert max_diff < 1e-5, f"Replay mismatch {cohort} s{seed}: {max_diff}"

    ret_dev = retention(ev_t2["dev_pred"], ev_l2n["dev_pred"], ev_num["dev_pred"], ds["yd"])["retained"]
    ret_test = retention(ev_t2["test_pred"], ev_l2n["test_pred"], ev_num["test_pred"], ds["yt"])["retained"]
    react = _weight_reaction(t2, p_l2n, th0, arch)

    return {
        "cohort": cohort, "arch": arch, "editor": editor, "seed": seed, "opt": opt_name,
        "edit_only_dev": ev_t2["dev_acc"], "edit_only_test": ev_t2["test_acc"],
        "num_only_dev": ev_num["dev_acc"], "num_only_test": ev_num["test_acc"],
        "l2n_dev": ev_l2n["dev_acc"], "l2n_test": ev_l2n["test_acc"],
        "l2n_dev_ce": ev_l2n["dev_ce"], "l2n_test_ce": ev_l2n["test_ce"],
        "h3_ret_dev": float(ret_dev), "h3_ret_test": float(ret_test),
        "reaction": react,
    }


def _agg(vals: list[float | None]) -> dict | None:
    clean = [v for v in vals if v is not None]
    if not clean:
        return None
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "n": len(clean),
    }


def main():
    t0 = time.perf_counter()
    d = data.load(include_test=True)
    ds_all = prepare_datasets(d)
    opts = ["adamw", "sgd_mom", "l2sp", "muon_hidden", "muon_all2d", "mezo_1k", "mezo_5k"]

    tasks = []
    for cohort, arch, editor, folder, seeds in COHORTS:
        for s in seeds:
            for opt_name in opts:
                tasks.append((cohort, arch, editor, folder, s, opt_name))

    n_workers = min(10, os.cpu_count() or 8)
    print(f"Launching {len(tasks)} optimizer tasks across {n_workers} CPU workers...")
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(ds_all,)) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())

    # Organize & aggregate
    summary = {"wall_s": time.perf_counter() - t0, "n_tasks": len(tasks), "n_workers": n_workers, "cohorts": {}}
    md_lines = [
        "# Cross-Editor R3 & R4 Optimizer Reaction Suite (`$0` CPU)",
        "",
        f"Executed `{len(tasks)}` paired evaluations across `{n_workers}` workers in `{summary['wall_s']:.2f} s`.",
        "",
    ]

    for cohort, arch, editor, folder, seeds in COHORTS:
        c_rows = [r for r in rows if r["cohort"] == cohort]
        summary["cohorts"][cohort] = {"arch": arch, "editor": editor, "opts": {}}
        md_lines.append(f"## {cohort} (`{arch}`, {editor}, `n={len(seeds)}`, `K=2`)")
        md_lines.append("| Opt | Num Dev | L2N Dev | Num Test* | L2N Test* | L2N-Num Test* | L2N-Edit Test* | H3 Ret Test* | Full Cos | Delta L2 | W1/E Cos (Ratio) | W2 Cos (Ratio) |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        for opt_name in opts:
            orows = sorted([r for r in c_rows if r["opt"] == opt_name], key=lambda r: r["seed"])
            k_first = "W1" if arch == "deepmlp" else "E"
            k_mid = "W2" if arch == "deepmlp" else "W_Q"
            agg = {
                "edit_only_dev": _agg([r["edit_only_dev"] for r in orows]),
                "edit_only_test": _agg([r["edit_only_test"] for r in orows]),
                "num_only_dev": _agg([r["num_only_dev"] for r in orows]),
                "num_only_test": _agg([r["num_only_test"] for r in orows]),
                "l2n_dev": _agg([r["l2n_dev"] for r in orows]),
                "l2n_test": _agg([r["l2n_test"] for r in orows]),
                "gap_l2n_num_dev": _agg([r["l2n_dev"] - r["num_only_dev"] for r in orows]),
                "gap_l2n_num_test": _agg([r["l2n_test"] - r["num_only_test"] for r in orows]),
                "gap_l2n_edit_test": _agg([r["l2n_test"] - r["edit_only_test"] for r in orows]),
                "h3_ret_dev": _agg([r["h3_ret_dev"] for r in orows]),
                "h3_ret_test": _agg([r["h3_ret_test"] for r in orows]),
                "full_cos": _agg([r["reaction"]["full_cos"] for r in orows]),
                "full_delta_l2": _agg([r["reaction"]["full_delta_l2"] for r in orows]),
                "full_norm_ratio": _agg([r["reaction"]["full_norm_ratio"] for r in orows]),
                "per_tensor": {},
                "per_seed": orows,
            }
            for tk in sorted(orows[0]["reaction"]["per_tensor"].keys()):
                agg["per_tensor"][tk] = {
                    "cos": _agg([r["reaction"]["per_tensor"][tk]["cos"] for r in orows]),
                    "norm_ratio": _agg([r["reaction"]["per_tensor"][tk]["norm_ratio"] for r in orows]),
                    "delta_l2": _agg([r["reaction"]["per_tensor"][tk]["delta_l2"] for r in orows]),
                }
            if arch == "deepmlp":
                agg["w1_edited_cos"] = _agg([r["reaction"]["w1_edited_cos"] for r in orows])
                agg["w1_edited_norm_ratio"] = _agg([r["reaction"]["w1_edited_norm_ratio"] for r in orows])
                agg["w1_unedited_cos"] = _agg([r["reaction"]["w1_unedited_cos"] for r in orows])
                agg["w1_unedited_norm_ratio"] = _agg([r["reaction"]["w1_unedited_norm_ratio"] for r in orows])

            summary["cohorts"][cohort]["opts"][opt_name] = agg
            pt = agg["per_tensor"]
            md_lines.append(
                f"| `{opt_name}` | "
                f"{100*agg['num_only_dev']['mean']:.2f} | {100*agg['l2n_dev']['mean']:.2f} | "
                f"{100*agg['num_only_test']['mean']:.2f} | {100*agg['l2n_test']['mean']:.2f} | "
                f"{100*agg['gap_l2n_num_test']['mean']:+.2f} | {100*agg['gap_l2n_edit_test']['mean']:+.2f} | "
                f"{100*agg['h3_ret_test']['mean']:.1f}% | "
                f"{agg['full_cos']['mean']:.3f} | {agg['full_delta_l2']['mean']:.2f} | "
                f"{pt[k_first]['cos']['mean']:.3f} ({pt[k_first]['norm_ratio']['mean']:.2f}x) | "
                f"{pt[k_mid]['cos']['mean']:.3f} ({pt[k_mid]['norm_ratio']['mean']:.2f}x) |"
            )
        md_lines.append("")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    (OUT_DIR / "tables.md").write_text("\n".join(md_lines))
    print(f"Done in {summary['wall_s']:.2f}s. Wrote {OUT_DIR / 'tables.md'}")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
