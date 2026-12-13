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
from src import data  # noqa: E402
from src.editor import run_trajectory  # noqa: E402
from src.model import init_params, train_adamw  # noqa: E402

PROTOCOL = json.load(open(ROOT / "protocol.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["pilot", "main"])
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
    G, lr, wd, K = PROTOCOL["G"], PROTOCOL["lr"], PROTOCOL["wd"], cfg["K"]
    d = data.load()
    out = ROOT / "results" / ((f"ext_tools_{a.tools}" if a.tools else a.phase)
                              + ("" if a.editor == "claude" else f"_{a.editor_model or a.editor}"))
    jobs = []
    for s in cfg["seeds"]:
        sd = out / f"seed{s}"
        sd.mkdir(parents=True, exist_ok=True)
        th0 = init_params(s)
        np.savez(sd / "theta0.npz", **th0)
        ng, log = train_adamw(th0, d["X_pool"], d["y_pool"], G, lr, wd, s)
        np.savez(sd / "num_only.npz", **ng)
        starts = {"llm_from_init": th0, "llm_after_num": ng}
        if a.mask_names:
            starts = {"llm_from_init": th0}
        for name, p in starts.items():
            if a.only and name != a.only:
                continue
            tag = name + ("_masked" if a.mask_names else "")
            jobs.append((sd / tag, p))
    print(f"{len(jobs)} trajectories x K={K} rounds", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        futs = {ex.submit(run_trajectory, p, d, K, path, a.mask_names,
                          lambda m: print(m, flush=True), a.tools, a.editor, a.editor_model, a.editor_thinking): path for path, p in jobs}
        for f in as_completed(futs):
            try:
                f.result()
                print(f"DONE {futs[f]}", flush=True)
            except Exception as e:  # keep other trajectories going; rerun resumes
                print(f"FAILED {futs[f]}: {e!r}", flush=True)
    print(f"total wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
