"""Local $0 unit tests for Option B (NO API calls, NO Claude CLI calls).

Verifies:
1. Parameter counts and byte-identical MLP theta0 / num_only checkpoints.
2. Byte-identical MLP no-tools prompt against frozen results/pilot/seed100/.
3. Prompt construction, JSON patch parsing/application (incl. batch token ops on E),
   strict-decrease acceptance, and checkpoint save/resume across logreg, deepmlp, attn640.
4. --max-tool-calls enforcement via MCP stdio tool_server (calc and numpy).
5. Output folder resolution, config.json metadata, and analyze_trajectories.py compatibility.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import analyze_trajectories as AT  # noqa: E402
from scripts import run_editing as RE  # noqa: E402
from src import attn_model, data, editor  # noqa: E402
from src.model import (  # noqa: E402
    ARCH_HPARAMS,
    evaluate,
    init_params,
    shapes_for_arch,
    train_adamw,
)


def _fake_resp(text: str) -> dict:
    return {
        "text": text,
        "wall_s": 0.01,
        "attempts": 1,
        "stop_reason": "end_turn",
        "models": ["mock-editor"],
        "usage": {
            "input_tokens": 100,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 50,
            "thinking_tokens": 10,
        },
        "cost_usd": 0.0,
        "session_id": None,
        "num_turns": 1,
    }


def test_models_and_mlp_parity(d: dict) -> None:
    expected_counts = {"mlp": 4146, "logreg": 514, "deepmlp": 4418, "attn640": 5538}
    for arch, n_exp in expected_counts.items():
        p = init_params(100, arch=arch)
        shapes = shapes_for_arch(arch)
        assert set(p.keys()) == set(shapes.keys()), f"{arch} keys mismatch"
        for k, sh in shapes.items():
            assert p[k].shape == sh, f"{arch}.{k} shape {p[k].shape} != {sh}"
        tot = sum(v.size for v in p.values())
        assert tot == n_exp, f"{arch} params {tot} != {n_exp}"

    # Byte-identical MLP theta0 and num_only
    th0 = init_params(100, arch="mlp")
    saved0 = dict(np.load(ROOT / "results/pilot/seed100/theta0.npz"))
    for k in saved0:
        assert np.array_equal(th0[k], saved0[k]), f"MLP theta0 mismatch on {k}"
    ng, _ = train_adamw(th0, d["X_pool"], d["y_pool"], 1000, 3e-4, 0.01, 100, arch="mlp")
    saved1 = dict(np.load(ROOT / "results/pilot/seed100/num_only.npz"))
    for k in saved1:
        assert np.array_equal(ng[k], saved1[k]), f"MLP num_only mismatch on {k}"

    # attn640 evaluate parity with src/attn_model.py
    vocab = attn_model.build_vocab(d["features"], d["pool_text"], n_words=640)
    assert len(vocab) == 641
    Xd, Md = attn_model.encode(d["dev_text"][:32], vocab)
    m_att = attn_model.init_model(100, len(vocab), True, d=8)
    p_att = init_params(100, arch="attn640")
    ev_new = evaluate(p_att, Xd, d["y_dev"][:32], M=Md, arch="attn640")
    ev_ref = attn_model.evaluate(m_att, Xd, Md, d["y_dev"][:32])
    assert abs(ev_new["acc"] - ev_ref["acc"]) < 1e-9
    assert abs(ev_new["ce"] - ev_ref["ce"]) < 1e-6
    print("[PASS] model shapes, param counts, MLP byte-identicality, attn640 eval parity")


def test_mlp_prompt_byte_identical(d: dict) -> None:
    pdir = ROOT / "results/pilot/seed100/llm_from_init"
    p0 = dict(np.load(pdir / "round00_params.npz"))
    r1_ref = (pdir / "round01_prompt.txt").read_text()
    r1_new = editor.build_prompt(p0, d, 1, 5, [], mask_names=False, tools=None, arch="mlp")
    assert r1_new == r1_ref, "round01 MLP prompt is NOT byte-identical!"

    rec1 = json.load(open(pdir / "round01.json"))
    p1 = dict(np.load(pdir / "round01_params.npz"))
    r2_ref = (pdir / "round02_prompt.txt").read_text()
    r2_new = editor.build_prompt(p1, d, 2, 5, [rec1], mask_names=False, tools=None, arch="mlp")
    assert r2_new == r2_ref, "round02 MLP prompt is NOT byte-identical!"
    print("[PASS] MLP no-tools prompt 100% byte-identical (round 1 & round 2)")


def test_mocked_trajectories_and_resume(d: dict, tmp: Path) -> None:
    vocab = attn_model.build_vocab(d["features"], d["pool_text"], n_words=640)
    Xp, Mp = attn_model.encode(d["pool_text"], vocab)
    d["_attn640_vocab"] = vocab
    d["_attn640_X_pool"] = Xp
    d["_attn640_M_pool"] = Mp

    # Patches designed to strictly decrease feedback CE in round 1, and reject in round 2 (no-op / worsening)
    patches = {
        "logreg": [
            json.dumps({
                "summary": "Boost positive lexicon weights and negative lexicon weights.",
                "ops": [
                    {"param": "W1", "op": "set", "rows": 1, "cols": ["good", "great", "best", "love", "fun"], "value": 2.0},
                    {"param": "W1", "op": "set", "rows": 0, "cols": ["bad", "not", "n't", "no", "nothing"], "value": 2.0},
                    {"param": "b1", "op": "set", "idx": [0, 1], "value": [0.0, 0.2]},
                ],
            }),
            json.dumps({
                "summary": "Deliberately bad bias to test rejection.",
                "ops": [{"param": "b1", "op": "set", "idx": 0, "value": 10.0}],
            }),
        ],
        "deepmlp": [
            json.dumps({
                "summary": "Wire unit 0 for pos and unit 1 for neg through layer 2 and output.",
                "ops": [
                    {"param": "W1", "op": "set", "rows": [0, 1], "cols": "all", "value": 0.0},
                    {"param": "W1", "op": "set", "rows": 0, "cols": ["good", "great", "best", "love", "fun"], "value": 2.0},
                    {"param": "W1", "op": "set", "rows": 1, "cols": ["bad", "not", "n't", "no", "nothing"], "value": 2.0},
                    {"param": "b1", "op": "set", "idx": [0, 1], "value": 0.0},
                    {"param": "W2", "op": "set", "rows": [0, 1], "cols": "all", "value": 0.0},
                    {"param": "W2", "op": "set", "rows": 0, "cols": 0, "value": 1.0},
                    {"param": "W2", "op": "set", "rows": 1, "cols": 1, "value": 1.0},
                    {"param": "b2", "op": "set", "idx": [0, 1], "value": 0.0},
                    {"param": "W3", "op": "set", "rows": "all", "cols": "all", "value": 0.0},
                    {"param": "W3", "op": "set", "rows": 1, "cols": 0, "value": 1.5},
                    {"param": "W3", "op": "set", "rows": 0, "cols": 1, "value": 1.5},
                    {"param": "b3", "op": "set", "idx": [0, 1], "value": [0.0, 0.1]},
                ],
            }),
            json.dumps({
                "summary": "Invalid out-of-vocab op to test invalid patch tracking.",
                "ops": [{"param": "W1", "op": "set", "rows": 0, "cols": ["not_a_real_word_xyz"], "value": 1.0}],
            }),
        ],
        "attn640": [
            json.dumps({
                "summary": "Assign d0=pos, d1=neg via batch token-row ops on E and route to W2.",
                "ops": [
                    {"op": "set", "tensor": "E", "tokens": "all", "dim": "all", "value": 0.0},
                    {"op": "set", "tensor": "pos_emb", "rows": "all", "cols": "all", "value": 0.0},
                    {"op": "set", "tensor": "E", "tokens": ["good", "great", "best", "love", "fun", "funny"], "dim": 0, "value": 2.0},
                    {"op": "set", "tensor": "E", "tokens": ["bad", "no", "not", "n't", "never", "nothing"], "dim": [1], "value": [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]},
                    {"op": "set", "tensor": "E", "tokens": ["[UNK]"], "dim": 2, "value": 0.1},
                    {"param": "b1", "op": "set", "idx": "all", "value": 0.0},
                    {"param": "W2", "op": "set", "rows": 1, "cols": 0, "value": 2.5},
                    {"param": "W2", "op": "set", "rows": 0, "cols": 1, "value": 2.5},
                ],
            }),
            json.dumps({
                "summary": "No-op round (equal CE -> rejected by strict < rule).",
                "ops": [],
            }),
        ],
    }

    for arch in ("logreg", "deepmlp", "attn640"):
        p0 = init_params(100, arch=arch)
        outdir = tmp / f"traj_{arch}"
        calls: list[str] = []

        def _make_mock(idx_offset: int, expected_arch: str):
            def _mock_call(prompt, **kwargs):
                calls.append(prompt)
                i = idx_offset + len(calls) - 1
                return _fake_resp(f"Reasoning for round.\n```json\n{patches[expected_arch][i]}\n```")
            return _mock_call

        patch_target = "src.editor.call_editor_gemini" if arch == "attn640" else "src.editor.call_editor"
        ed_kind = "gemini" if arch == "attn640" else "claude"

        # Step 1: Run K=1
        with mock.patch(patch_target, side_effect=_make_mock(0, arch)):
            p1, h1 = editor.run_trajectory(p0, d, K=1, outdir=outdir, log=lambda *_: None,
                                           editor=ed_kind, arch=arch)
        assert len(calls) == 1
        assert h1[0]["outcome"] == "accepted", f"{arch} round 1 should be accepted, got {h1[0]}"
        assert h1[0]["ce_after"] < h1[0]["ce_before"]
        assert h1[0]["arch"] == arch
        if arch == "attn640":
            assert abs(float(p1["E"][vocab.index("good"), 0]) - 2.0) < 1e-6
            assert abs(float(p1["E"][vocab.index("bad"), 1]) - 2.0) < 1e-6
            assert "tokens (len=" in calls[0]
            assert "semantic roles" in calls[0]

        # Step 2: Resume to K=2 -> round 1 must NOT re-call editor
        calls.clear()
        with mock.patch(patch_target, side_effect=_make_mock(1, arch)):
            p2, h2 = editor.run_trajectory(p0, d, K=2, outdir=outdir, log=lambda *_: None,
                                           editor=ed_kind, arch=arch)
        assert len(calls) == 1, f"{arch} resume should only call editor once for round 2, got {len(calls)}"
        assert len(h2) == 2
        expected_r2_outcome = "invalid" if arch == "deepmlp" else "rejected"
        assert h2[1]["outcome"] == expected_r2_outcome, f"{arch} r2 outcome {h2[1]['outcome']} != {expected_r2_outcome}"
        for k_name in p1:
            assert np.array_equal(p2[k_name], p1[k_name]), f"{arch} rejected/invalid round 2 modified {k_name}"
        print(f"[PASS] {arch}: prompt, batch/matrix patch, CE strict-decrease, save & resume")


def test_max_tool_calls_enforcement(d: dict, tmp: Path) -> None:
    # Prompt text reflects --max-tool-calls
    p_mlp = init_params(100, arch="mlp")
    txt8 = editor.build_prompt(p_mlp, d, 1, 3, [], tools="numpy", arch="mlp", max_tool_calls=8)
    assert "At most 8 calls this round." in txt8

    # MCP server cap check for calc
    calc_log = tmp / "calc_toolcalls.jsonl"
    srv = editor._MCPTools("calc", calc_log, None, max_tool_calls=2)
    try:
        r1, e1 = srv.call("calc", {"expression": "1 + 2"})
        assert not e1 and r1 == "3"
        r2, e2 = srv.call("calc", {"expression": "4 * 5"})
        assert not e2 and r2 == "20"
        r3, e3 = srv.call("calc", {"expression": "6 + 7"})
        assert e3 and "tool budget exhausted (2 calls this round)" in r3
    finally:
        srv.close()
    assert sum(1 for _ in open(calc_log)) == 3

    # MCP server numpy sandbox check with attn640 state
    vocab = attn_model.build_vocab(d["features"], d["pool_text"], n_words=640)
    Xp, Mp = attn_model.encode(d["pool_text"], vocab)
    fb = d["feedback_idx"]
    p_att = init_params(100, arch="attn640")
    ts_path = tmp / "attn_toolstate.npz"
    np.savez(ts_path, **p_att, X_shown=Xp[fb[:4]], M_shown=Mp[fb[:4]],
             y_shown=d["y_pool"][fb[:4]], features=np.array(vocab))
    np_log = tmp / "numpy_toolcalls.jsonl"
    srv2 = editor._MCPTools("numpy", np_log, ts_path, max_tool_calls=2)
    try:
        r1, e1 = srv2.call("python", {"code": "print(E.shape, W_Q.shape, X_shown.shape, M_shown.shape, len(features))"})
        assert not e1, f"numpy attn640 failed: {r1}"
        assert "(641, 8) (8, 8) (4, 24) (4, 24) 641" in r1
        r2, e2 = srv2.call("python", {"code": "print('ok')"})
        assert not e2
        r3, e3 = srv2.call("python", {"code": "print('over')"})
        assert e3 and "tool budget exhausted (2 calls this round)" in r3
    finally:
        srv2.close()
    print("[PASS] --max-tool-calls enforcement in tool_server & prompt text")


def test_runner_and_analyze_integration(d: dict, tmp: Path) -> None:
    assert RE.resolve_outdir("pilot", "mlp", None, "claude", None) == ROOT / "results/pilot"
    assert RE.resolve_outdir("pilot", "mlp", "numpy", "gemini", "gemini-4-neon") == ROOT / "results/ext_tools_numpy_gemini-4-neon"
    assert RE.resolve_outdir("main", "logreg", None, "claude", None) == ROOT / "results/ext_scale_logreg"
    assert RE.resolve_outdir("main", "deepmlp", None, "claude", None) == ROOT / "results/ext_scale_deepmlp"
    assert RE.resolve_outdir("main", "attn640", None, "gemini", "gemini-4-neon") == ROOT / "results/ext_scale_attn640_gemini-4-neon"

    # End-to-end CLI run_editing on attn640 in tmpdir (mocked Gemini, K=1) + analyze_trajectories.analyze_folder
    cli_out = tmp / "ext_scale_attn640_gemini-4-neon"
    noop = "No-op.\n```json\n{\"summary\": \"no-op\", \"ops\": []}\n```"
    argv_bak = sys.argv
    try:
        sys.argv = [
            "run_editing.py", "pilot", "--arch", "attn640", "--seeds", "100",
            "--k-init", "1", "--k-post", "1", "--editor", "gemini",
            "--editor-model", "gemini-4-neon", "--editor-thinking", "medium",
            "--max-workers", "1", "--outdir", str(cli_out),
        ]
        with mock.patch("src.editor.call_editor_gemini", return_value=_fake_resp(noop)):
            RE.main()
    finally:
        sys.argv = argv_bak

    cfg = json.load(open(cli_out / "config.json"))
    assert cfg["arch"] == "attn640"
    assert cfg["lr"] == ARCH_HPARAMS["attn640"]["lr"]
    assert cfg["wd"] == ARCH_HPARAMS["attn640"]["wd"]
    assert cfg["k_init"] == 1 and cfg["k_post"] == 1

    # Verify analyze_trajectories replays num_only with max_abs_diff == 0
    # Use ROOT-relative check only via analyze_folder; patch relative_to fallback if tmp is outside ROOT
    with mock.patch.object(Path, "relative_to", return_value=Path("tmp_attn")):
        res = AT.analyze_folder(cli_out, d, include_test=False)
    assert res is not None
    assert res["arch"] == "attn640"
    assert res["hparams"]["lr"] == ARCH_HPARAMS["attn640"]["lr"]
    assert res["max_replay_diff"] < 1e-6
    print("[PASS] run_editing CLI + config.json + analyze_trajectories replay integration")


def main() -> None:
    d = data.load()
    tmp = Path(tempfile.mkdtemp(prefix="wsp_unit_"))
    try:
        test_models_and_mlp_parity(d)
        test_mlp_prompt_byte_identical(d)
        test_mocked_trajectories_and_resume(d, tmp)
        test_max_tool_calls_enforcement(d, tmp)
        test_runner_and_analyze_integration(d, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("ALL OPTION B UNIT TESTS PASSED ($0, 0 API calls)")


if __name__ == "__main__":
    main()
