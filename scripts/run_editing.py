"""Run the LLM editing trajectories for one phase.

Per seed s (theta_0 = init_params(s)), two distinct editor trajectories, each with its own
independent context and only its own feedback:
  llm_from_init : T_K(theta_0)            -> also the prefix of LLM -> numerical
  llm_after_num : T_K(N_G(theta_0))       -> Numerical -> LLM
N_G(theta_0) (numerical-only) is the shared prefix checkpoint. Trajectories run in parallel
across seeds; rounds within a trajectory are sequential. Resumable.

usage: python scripts/run_editing.py pilot|main [--mask-names]
       python scripts/run_editing.py pilot --tools calc|numpy   (tool-use extension, not part of
           the frozen protocol: pilot seeds and K, results in results/ext_tools_<mode>/)
       ... --editor gemini   (Gemini 4 Neon editor; results go to <dir>_gemini/, e.g. results/pilot_gemini/)
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import attn_model, data  # noqa: E402
from src.editor import EDITOR_EFFORT, EDITOR_MODEL, GEMINI_MODEL, GEMINI_THINKING, run_trajectory  # noqa: E402
from src.model import ARCHES, ARCH_HPARAMS, init_params, train_adamw  # noqa: E402

PROTOCOL = json.load(open(ROOT / "protocol.json"))


def resolve_outdir(phase: str, arch: str, tools: str | None, editor: str,
                   editor_model: str | None, outdir: str | None = None) -> Path:
    if outdir:
        return Path(outdir)
    if arch == "mlp":
        base = f"ext_tools_{tools}" if tools else phase
    else:
        base = f"ext_scale_{arch}" + (f"_tools_{tools}" if tools else "")
    suffix = "" if editor == "claude" else f"_{editor_model or editor}"
    return ROOT / "results" / f"{base}{suffix}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["pilot", "main"])
    ap.add_argument("--arch", choices=list(ARCHES), default="mlp",
                    help="target model architecture (default: mlp)")
    ap.add_argument("--k-init", type=int, default=None, help="rounds for llm_from_init (default: phase K)")
    ap.add_argument("--k-post", type=int, default=None, help="rounds for llm_after_num (default: phase K)")
    ap.add_argument("--max-tool-calls", type=int, default=30, help="per-round tool call cap (default: 30)")
    ap.add_argument("--lr", type=float, default=None, help="AdamW lr override (default: per-arch default)")
    ap.add_argument("--wd", type=float, default=None, help="AdamW wd override (default: per-arch default)")
    ap.add_argument("--G", type=int, default=None, help="AdamW steps G override (default: protocol G)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="seed list override (default: phase seeds)")
    ap.add_argument("--max-workers", type=int, default=None, help="max concurrent trajectories (default: all)")
    ap.add_argument("--outdir", default=None, help="optional explicit output directory override")
    ap.add_argument("--mask-names", action="store_true", help="optional extension: hide feature names")
    ap.add_argument("--tools", choices=["calc", "calcdot", "numpy"], default=None,
                    help="extension: give the editor one restricted tool")
    ap.add_argument("--only", choices=["llm_from_init", "llm_after_num"], default=None)
    ap.add_argument("--editor", choices=["claude", "gemini"], default="claude",
                    help="editor backend; gemini = gemini-4-neon via API (GEMINI_API_KEY in env or .env)")
    ap.add_argument("--editor-model", default=None,
                    help="Gemini model override, e.g. gemini-3.8-flash for cheap framework tests")
    ap.add_argument("--editor-thinking", choices=["low", "medium", "high"], default=None,
                    help="Gemini thinking level (default high, as in the study; low for smoke tests)")
    a = ap.parse_args()
    cfg = PROTOCOL[a.phase]
    hp = ARCH_HPARAMS[a.arch]
    G = a.G if a.G is not None else int(PROTOCOL["G"])
    lr = a.lr if a.lr is not None else float(hp["lr"])
    wd = a.wd if a.wd is not None else float(hp["wd"])
    batch_size = int(hp.get("batch_size", PROTOCOL["batch_size"]))
    k_init = a.k_init if a.k_init is not None else int(cfg["K"])
    k_post = a.k_post if a.k_post is not None else int(cfg["K"])
    seeds = a.seeds if a.seeds is not None else list(cfg["seeds"])

    d = data.load()
    if a.arch == "attn640":
        vocab = attn_model.build_vocab(d["features"], d["pool_text"], n_words=640)
        Xp, Mp = attn_model.encode(d["pool_text"], vocab)
        d["_attn640_vocab"] = vocab
        d["_attn640_X_pool"] = Xp
        d["_attn640_M_pool"] = Mp
    else:
        Xp, Mp = d["X_pool"], None

    out = resolve_outdir(a.phase, a.arch, a.tools, a.editor, a.editor_model, a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    if out.name not in ("main", "pilot"):
        run_cfg = {
            "phase": a.phase,
            "arch": a.arch,
            "seeds": seeds,
            "k_init": k_init,
            "k_post": k_post,
            "G": G,
            "lr": lr,
            "wd": wd,
            "batch_size": batch_size,
            "tools": a.tools,
            "max_tool_calls": a.max_tool_calls if a.tools else None,
            "mask_names": a.mask_names,
            "editor": a.editor,
            "editor_model": (a.editor_model or GEMINI_MODEL) if a.editor == "gemini" else EDITOR_MODEL,
            "editor_thinking": (a.editor_thinking or GEMINI_THINKING) if a.editor == "gemini" else EDITOR_EFFORT,
        }
        json.dump(run_cfg, open(out / "config.json", "w"), indent=1)

    jobs = []
    for s in seeds:
        sd = out / f"seed{s}"
        sd.mkdir(parents=True, exist_ok=True)
        th0 = init_params(s, arch=a.arch)
        np.savez(sd / "theta0.npz", **th0)
        ng, _ = train_adamw(th0, Xp, d["y_pool"], G, lr, wd, s,
                            batch_size=batch_size, M=Mp, arch=a.arch)
        np.savez(sd / "num_only.npz", **ng)
        starts = {"llm_from_init": (th0, k_init), "llm_after_num": (ng, k_post)}
        if a.mask_names:
            starts = {"llm_from_init": (th0, k_init)}
        for name, (p, k_traj) in starts.items():
            if a.only and name != a.only:
                continue
            tag = name + ("_masked" if a.mask_names else "")
            jobs.append((sd / tag, p, k_traj))
    workers = max(1, min(len(jobs), a.max_workers)) if a.max_workers else max(1, len(jobs))
    print(f"arch={a.arch} {len(jobs)} trajectories (K_init={k_init}, K_post={k_post}, "
          f"lr={lr:g}, wd={wd:g}, G={G}, workers={workers}) -> {out}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_trajectory, p, d, k_traj, path, a.mask_names,
                          lambda m: print(m, flush=True), a.tools, a.editor,
                          a.editor_model, a.editor_thinking, a.arch, a.max_tool_calls): path
                for path, p, k_traj in jobs}
        for f in as_completed(futs):
            try:
                f.result()
                print(f"DONE {futs[f]}", flush=True)
            except Exception as e:  # keep other trajectories going; rerun resumes
                print(f"FAILED {futs[f]}: {e!r}", flush=True)
    print(f"total wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
