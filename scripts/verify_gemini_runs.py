"""Verify all finished Gemini trajectories by deterministic prompt, patch, CE, and weight replay.

Supports mlp, logreg, deepmlp, and attn640 (including batch token-row ops `tokens` on E).
Read-only over results/; makes zero API calls.

Usage:
    .venv/bin/python scripts/verify_gemini_runs.py [folder ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import attn_model, data  # noqa: E402
from src.editor import (  # noqa: E402
    PatchError,
    _arch_feedback,
    apply_patch,
    build_prompt,
    extract_patch,
    n_changed,
    shown_errors,
)
from src.model import ARCH_HPARAMS, evaluate, init_params, train_adamw  # noqa: E402


def _eq_params(a: dict, b: dict) -> bool:
    return set(a.keys()) == set(b.keys()) and all(np.array_equal(a[k], b[k]) for k in a)


def _max_diff(a: dict, b: dict) -> float:
    return max(float(np.abs(a[k] - b[k]).max()) for k in a)


def _prepare_data_for_arch(d: dict, arch: str) -> tuple[np.ndarray, np.ndarray | None]:
    if arch == "attn640":
        if "_attn640_vocab" not in d:
            vocab = attn_model.build_vocab(d["features"], d["pool_text"], n_words=640)
            Xp, Mp = attn_model.encode(d["pool_text"], vocab)
            d["_attn640_vocab"] = vocab
            d["_attn640_X_pool"] = Xp
            d["_attn640_M_pool"] = Mp
        return d["_attn640_X_pool"], d["_attn640_M_pool"]
    return d["X_pool"], None


def _is_gemini_folder(folder: Path) -> bool:
    for rf in folder.glob("seed*/llm_*/round01.json"):
        rec = json.load(open(rf))
        if str(rec.get("editor_model", "")).startswith("gemini"):
            return True
    return False


def discover_gemini_folders(targets: list[str] | None) -> list[Path]:
    if targets:
        out = []
        for t in targets:
            p = Path(t)
            if not p.is_absolute():
                p = ROOT / t if (ROOT / t).exists() else ROOT / "results" / t
            out.append(p)
        return out
    res_root = ROOT / "results"
    return sorted(p for p in res_root.iterdir() if p.is_dir() and _is_gemini_folder(p))


def verify_folder(folder: Path, d: dict, protocol: dict) -> dict:
    cfg = json.load(open(folder / "config.json")) if (folder / "config.json").exists() else {}
    seeds = sorted(
        [int(p.name[4:]) for p in folder.iterdir() if p.is_dir() and p.name.startswith("seed")]
    )
    sample_r1 = json.load(open(next(folder.glob("seed*/llm_from_init/round01.json"))))
    arch = cfg.get("arch") or sample_r1.get("arch", "mlp")
    hp = ARCH_HPARAMS[arch]
    G = int(cfg.get("G", protocol["G"]))
    lr = float(cfg.get("lr", hp["lr"]))
    wd = float(cfg.get("wd", hp["wd"]))
    batch_size = int(cfg.get("batch_size", hp["batch_size"]))
    tools = cfg.get("tools", sample_r1.get("tools"))
    max_tool_calls = int(cfg.get("max_tool_calls") or sample_r1.get("max_tool_calls") or 30)
    mask_names = bool(cfg.get("mask_names", False))

    Xp, Mp = _prepare_data_for_arch(d, arch)
    Xf, Mf, yf, names = _arch_feedback(arch, d)

    failures: list[str] = []
    n_trajs = 0
    n_rounds = 0
    n_accepted = 0
    n_rejected = 0
    n_invalid = 0
    max_ce_err = 0.0
    max_adamw_diff = 0.0
    ng_pilot_byte_checks: list[tuple[int, bool]] = []

    for s in seeds:
        sd = folder / f"seed{s}"
        # The paired Astra runs reuse the archived Gemini starts exactly. Even
        # seeded PyTorch initialization can differ in the last bit across hosts.
        paired = cfg.get("editor") == "astra"
        source = ROOT / "results" / f"ext_scale_{arch}_gemini-4-neon" / sd.name
        th0_expected = dict(np.load(source / "theta0.npz")) if paired else init_params(s, arch=arch)
        th0_saved = dict(np.load(sd / "theta0.npz"))
        if not _eq_params(th0_saved, th0_expected):
            failures.append(f"seed{s}: theta0.npz differs from expected start for {arch}")

        if paired:
            ng_expected = dict(np.load(source / "num_only.npz"))
        else:
            ng_expected, _ = train_adamw(
                th0_expected, Xp, d["y_pool"], G, lr, wd, s, batch_size=batch_size, M=Mp, arch=arch
            )
        ng_saved = dict(np.load(sd / "num_only.npz"))
        adiff = _max_diff(ng_saved, ng_expected)
        max_adamw_diff = max(max_adamw_diff, adiff)
        if adiff > (0 if paired else 1e-6):
            failures.append(f"seed{s}: num_only.npz max_diff={adiff:.3e}")

        pilot_ng = ROOT / "results/pilot" / f"seed{s}/num_only.npz"
        if arch == "mlp" and pilot_ng.exists():
            same_bytes = (sd / "num_only.npz").read_bytes() == pilot_ng.read_bytes()
            ng_pilot_byte_checks.append((s, same_bytes))
            if not same_bytes:
                failures.append(f"seed{s}: num_only.npz not byte-identical to results/pilot/seed{s}/num_only.npz")

        for traj_name, p_start in [("llm_from_init", th0_expected), ("llm_after_num", ng_saved)]:
            td = sd / traj_name
            if not td.exists():
                failures.append(f"seed{s}/{traj_name}: missing trajectory dir")
                continue
            n_trajs += 1
            r0 = dict(np.load(td / "round00_params.npz"))
            if not _eq_params(r0, p_start):
                failures.append(f"seed{s}/{traj_name}: round00_params.npz != start checkpoint")

            rfiles = sorted(td.glob("round[0-9][0-9].json"))
            K = len(rfiles)
            params = {k: v.copy() for k, v in p_start.items()}
            hist: list[dict] = []

            for k in range(1, K + 1):
                n_rounds += 1
                rec = json.load(open(td / f"round{k:02d}.json"))
                prompt = build_prompt(
                    params, d, k, K, hist, mask_names=mask_names, tools=tools,
                    arch=arch, max_tool_calls=max_tool_calls,
                )
                saved_prompt = (td / f"round{k:02d}_prompt.txt").read_text()
                if prompt != saved_prompt:
                    failures.append(f"seed{s}/{traj_name}/R{k}: regenerated prompt != saved prompt")
                sha = hashlib.sha256(prompt.encode()).hexdigest()
                if sha != rec["prompt_sha256"]:
                    failures.append(f"seed{s}/{traj_name}/R{k}: prompt_sha256 mismatch")

                ce_b = evaluate(params, Xf, yf, M=Mf, arch=arch)["ce"]
                max_ce_err = max(max_ce_err, abs(ce_b - rec["ce_before"]))
                if abs(ce_b - rec["ce_before"]) > 1e-9:
                    failures.append(f"seed{s}/{traj_name}/R{k}: ce_before {ce_b} != {rec['ce_before']}")

                if tools == "numpy":
                    ts_path = td / f"round{k:02d}_toolstate.npz"
                    if not ts_path.exists():
                        failures.append(f"seed{s}/{traj_name}/R{k}: missing toolstate.npz")
                    else:
                        ts = dict(np.load(ts_path))
                        sh = shown_errors(params, d, arch=arch)
                        if not np.array_equal(ts["X_shown"], Xf[sh]) or not np.array_equal(ts["y_shown"], yf[sh]):
                            failures.append(f"seed{s}/{traj_name}/R{k}: toolstate X_shown/y_shown mismatch")
                        for pk in params:
                            if not np.array_equal(ts[pk], params[pk]):
                                failures.append(f"seed{s}/{traj_name}/R{k}: toolstate param {pk} mismatch")

                resp = (td / f"round{k:02d}_response.txt").read_text()
                saved_p = dict(np.load(td / f"round{k:02d}_params.npz"))

                try:
                    patch_resp = extract_patch(resp)
                    cand = apply_patch(params, patch_resp, names, arch=arch)
                except PatchError as e:
                    n_invalid += 1
                    expected_err = f"Invalid patch: {e}."
                    if rec["outcome"] != "invalid":
                        failures.append(f"seed{s}/{traj_name}/R{k}: expected valid but got PatchError {e}")
                    if rec.get("error") != expected_err:
                        failures.append(f"seed{s}/{traj_name}/R{k}: error {rec.get('error')!r} != {expected_err!r}")
                    if (td / f"round{k:02d}_patch.json").exists():
                        failures.append(f"seed{s}/{traj_name}/R{k}: patch.json exists on invalid round")
                    if not _eq_params(params, saved_p):
                        failures.append(f"seed{s}/{traj_name}/R{k}: saved_p mutated on invalid round")
                    if abs(ce_b - rec["ce_after"]) > 1e-9:
                        failures.append(f"seed{s}/{traj_name}/R{k}: ce_after changed on invalid round")
                    hist.append(rec)
                    continue

                patch_file = json.load(open(td / f"round{k:02d}_patch.json"))
                if patch_resp != patch_file:
                    failures.append(f"seed{s}/{traj_name}/R{k}: extract_patch(resp) != patch.json")

                ce_c = evaluate(cand, Xf, yf, M=Mf, arch=arch)["ce"]
                max_ce_err = max(max_ce_err, abs(ce_c - rec["ce_candidate"]))
                if abs(ce_c - rec["ce_candidate"]) > 1e-9:
                    failures.append(f"seed{s}/{traj_name}/R{k}: ce_candidate {ce_c} != {rec['ce_candidate']}")

                accepted = ce_c < ce_b
                if accepted != (rec["outcome"] == "accepted"):
                    failures.append(f"seed{s}/{traj_name}/R{k}: accept mismatch ({accepted} vs {rec['outcome']})")
                if accepted:
                    n_accepted += 1
                    params = cand
                else:
                    n_rejected += 1

                if n_changed(p_start if k == 1 and False else dict(np.load(td / f"round{k-1:02d}_params.npz")), cand) != rec["n_params_changed"]:
                    failures.append(f"seed{s}/{traj_name}/R{k}: n_params_changed mismatch")
                if rec["summary"] != str(patch_resp.get("summary", ""))[:500]:
                    failures.append(f"seed{s}/{traj_name}/R{k}: summary mismatch")
                if not _eq_params(params, saved_p):
                    failures.append(f"seed{s}/{traj_name}/R{k}: saved round{k:02d}_params.npz != replayed params")

                ce_a = evaluate(params, Xf, yf, M=Mf, arch=arch)["ce"]
                max_ce_err = max(max_ce_err, abs(ce_a - rec["ce_after"]))
                if abs(ce_a - rec["ce_after"]) > 1e-9:
                    failures.append(f"seed{s}/{traj_name}/R{k}: ce_after {ce_a} != {rec['ce_after']}")

                hist.append(rec)

    return {
        "folder": folder.name,
        "arch": arch,
        "seeds": seeds,
        "trajectories": n_trajs,
        "rounds": n_rounds,
        "accepted": n_accepted,
        "rejected": n_rejected,
        "invalid": n_invalid,
        "max_ce_err": max_ce_err,
        "max_adamw_diff": max_adamw_diff,
        "ng_pilot_byte_checks": ng_pilot_byte_checks,
        "failures": failures,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*", help="Result folders to verify (default: all Gemini folders in results/)")
    args = ap.parse_args()

    protocol = json.load(open(ROOT / "protocol.json"))
    d = data.load()
    folders = discover_gemini_folders(args.targets)
    if not folders:
        print("No Gemini folders found.", file=sys.stderr)
        sys.exit(1)

    total_failures = 0
    for folder in folders:
        res = verify_folder(folder, d, protocol)
        status = "PASS" if not res["failures"] else f"FAIL ({len(res['failures'])})"
        print(
            f"[{status}] {res['folder']} (arch={res['arch']}, seeds={res['seeds']}, "
            f"trajs={res['trajectories']}, rounds={res['rounds']}: "
            f"{res['accepted']} acc / {res['rejected']} rej / {res['invalid']} inv, "
            f"max_ce_err={res['max_ce_err']:.2e}, max_adamw_diff={res['max_adamw_diff']:.2e})"
        )
        if res["ng_pilot_byte_checks"]:
            print(f"       N_G(theta0) byte-identical to results/pilot/: {res['ng_pilot_byte_checks']}")
        for f in res["failures"]:
            print(f"  ERROR: {f}")
        total_failures += len(res["failures"])

    sys.exit(1 if total_failures else 0)


if __name__ == "__main__":
    main()
