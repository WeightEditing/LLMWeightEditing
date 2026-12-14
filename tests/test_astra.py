"""Offline eight-seed replay using five saved Astra seeds and three Gemini fixtures."""
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_astra  # noqa: E402
from src import astra, editor  # noqa: E402


class AstraTest(unittest.TestCase):
    def test_handshake_reset_retries_same_round(self):
        reset = URLError(ConnectionResetError(54, "Connection reset by peer"))
        answer = {"status": "completed", "model": astra.MODEL, "id": "offline",
                  "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
                  "usage": {"input_tokens": 1000, "output_tokens": 100}}
        with patch.object(astra, "_post", side_effect=[reset, answer]) as post, \
                patch.object(astra.time, "sleep") as pause:
            result = astra.call_editor_astra("prompt", "system", "offline-key")
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(result["text"], "ok")
        self.assertEqual(post.call_args_list[0], post.call_args_list[1])
        pause.assert_called_once_with(5)

    def test_auth_error_does_not_echo_credentials_or_retry(self):
        error = HTTPError(astra.URL, 401, "Unauthorized", {}, io.BytesIO(b'{"error":{"message":"secret"}}'))
        with patch.object(astra, "_post", side_effect=error) as post:
            with self.assertRaisesRegex(RuntimeError, "401") as exc:
                astra.call_editor_astra("prompt", "system", "secret")
        self.assertNotIn("secret", str(exc.exception))
        post.assert_called_once()

    def test_extend_five_seeds_and_resume(self):
        fixtures = {}
        for arch in ("deepmlp", "attn640"):
            ref = ROOT / "results" / f"ext_scale_{arch}_gemini-4-neon"
            for s in range(5, 8):
                for path in (ref / f"seed{s}").glob("llm_*/round??_prompt.txt"):
                    fixtures[path.read_text()] = path.with_name(path.name.replace("prompt", "response"))
        self.assertEqual(len(fixtures), 30)

        def post(body, key):
            self.assertEqual(body["model"], "gpt-6.2-astra")
            self.assertEqual(body["reasoning"]["effort"], "medium")
            self.assertEqual(body["input"][0]["content"], editor.SYSTEM_PROMPT)
            self.assertFalse(body.get("tools"))
            self.assertNotIn("previous_response_id", body)
            answer = fixtures.pop(body["input"][1]["content"]).read_text()
            return {"status": "completed", "model": body["model"], "id": f"offline-{len(fixtures)}",
                    "output": [{"type": "reasoning"}, {"type": "message", "content": [
                        {"type": "output_text", "text": answer}]}],
                    "usage": {"input_tokens": 30000, "output_tokens": 10000,
                              "input_tokens_details": {"cached_tokens": 10000, "cache_write_tokens": 5000},
                              "output_tokens_details": {"reasoning_tokens": 8000}}}

        def interrupt(body, key):
            if len(fixtures) == 29:
                raise ConnectionError("simulated interruption")
            return post(body, key)

        with tempfile.TemporaryDirectory() as tmp, patch("getpass.getpass", return_value="offline-key"):
            results = Path(tmp)
            for arch in ("deepmlp", "attn640"):
                name = f"ext_scale_{arch}_gpt-6.2-astra"
                shutil.copytree(ROOT / "results" / name, results / name)
            with patch.object(astra, "_post", side_effect=interrupt):
                with self.assertRaises(ConnectionError):
                    run_astra.run(results)
            with patch.object(astra, "_post", side_effect=post) as resumed:
                run_astra.run(results)
                self.assertEqual(resumed.call_count, 29)
            self.assertFalse(fixtures)
            for arch in ("deepmlp", "attn640"):
                original = ROOT / "results" / f"ext_scale_{arch}_gpt-6.2-astra"
                out = results / f"{original.name}_n8"
                ref = ROOT / "results" / f"ext_scale_{arch}_gemini-4-neon"
                summary = json.loads((out / "summary_with_test.json").read_text())
                self.assertEqual(summary["seeds"], list(range(8)))
                self.assertEqual(set(summary["per_seed"]), set(map(str, range(8))))
                self.assertEqual(set(summary["aggregate"]["2"]), {"llm_only", "llm_then_num", "num_then_llm"})
                self.assertEqual(len(list(out.glob("seed*/llm_then_num/round??_params.npz"))), 24)
                self.assertEqual(len(list(out.glob("seed*/llm_*/round??.json"))), 40)
                for source in original.glob("seed*/llm_*/round*"):
                    if source.parent.name == "llm_then_num":
                        continue
                    relative = source.relative_to(original)
                    self.assertEqual((results / original.name / relative).read_bytes(), source.read_bytes())
                    self.assertEqual((out / relative).read_bytes(), source.read_bytes())
                for path in out.glob("seed[5-7]/llm_*/round??.json"):
                    record = json.loads(path.read_text())
                    expected_record = json.loads((ref / path.relative_to(out)).read_text())
                    self.assertEqual(record["outcome"], expected_record["outcome"])
                    self.assertEqual(record["cost_usd"], 0.574)
                    self.assertEqual(record["usage"]["thinking_tokens"], 8000)
                    weights = path.with_name(path.stem + "_params.npz")
                    with np.load(weights) as actual, np.load(ref / weights.relative_to(out)) as expected:
                        for name in expected:
                            np.testing.assert_array_equal(actual[name], expected[name])


if __name__ == "__main__":
    unittest.main()
