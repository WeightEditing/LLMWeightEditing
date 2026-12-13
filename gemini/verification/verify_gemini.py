import json, sys, hashlib
from pathlib import Path
import numpy as np
ROOT = Path("/Users/mishazher/Projects/NLP/FinalProject")
sys.path.insert(0, str(ROOT))
from src import data
from src.model import init_params, evaluate
from src.editor import build_prompt, extract_patch, apply_patch, n_changed

G = ROOT / "gemini/results_calc_seed100/seed100/llm_from_init"
C = ROOT / "results/ext_tools_calc/seed100/llm_from_init"
d = data.load()
fb = d["feedback_idx"]; Xf, yf = d["X_pool"][fb], d["y_pool"][fb]
ld = lambda p: dict(np.load(p))
eq = lambda a, b: all(np.array_equal(a[k], b[k]) for k in a)

th0 = init_params(100)
print("round00 == init_params(100):", eq(ld(G/"round00_params.npz"), th0))
print("round00 == Claude calc round00:", eq(ld(G/"round00_params.npz"), ld(C/"round00_params.npz")))

params, hist = th0, []
for k in range(1, 6):
    rec = json.load(open(G/f"round{k:02d}.json"))
    prompt = build_prompt(params, d, k, 5, hist, tools="calc")
    saved = (G/f"round{k:02d}_prompt.txt").read_text()
    sha = hashlib.sha256(prompt.encode()).hexdigest()
    resp = (G/f"round{k:02d}_response.txt").read_text()
    patch_resp = extract_patch(resp)
    patch_file = json.load(open(G/f"round{k:02d}_patch.json"))
    cand = apply_patch(params, patch_resp, d["features"])
    ce_b = evaluate(params, Xf, yf)["ce"]; ce_c = evaluate(cand, Xf, yf)["ce"]
    savedp = ld(G/f"round{k:02d}_params.npz")
    print(f"R{k}: prompt_regen==saved {prompt==saved} sha_rec_ok {sha==rec['prompt_sha256']} "
          f"patch(resp)==patch.json {patch_resp==patch_file} params_match {eq(cand,savedp)} "
          f"ce_before {ce_b:.6f} (rec {rec['ce_before']:.6f}) ce_cand {ce_c:.6f} (rec {rec['ce_candidate']:.6f}) "
          f"accept_ok {(ce_c<ce_b)==(rec['outcome']=='accepted')} nchanged {n_changed(params,cand)} (rec {rec['n_params_changed']}) "
          f"summary_ok {rec['summary']==str(patch_resp.get('summary',''))[:500]}")
    if not prompt == saved:
        import difflib
        print("".join(list(difflib.unified_diff(saved.splitlines(1), prompt.splitlines(1), "saved", "regen"))[:40]))
    if ce_c < ce_b: params = cand
    hist.append(rec)
