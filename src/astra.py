"""Stateless, tool-free GPT-6.2 Astra editor for the R3/R4 replication."""
from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request

MODEL = "gpt-6.2-astra"
EFFORT = "medium"
URL = "https://api.openai.com/v1/responses"


def _post(body: dict, key: str) -> dict:
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    req.add_unredirected_header("Authorization", f"Bearer {key}")
    with urllib.request.urlopen(req, timeout=900) as response:
        return json.load(response)


def call_editor_astra(prompt: str, system_prompt: str, key: str) -> dict:
    """Keep the same system/user text, output budget and patch contract as Gemini."""
    if not key or not key.isascii() or any(c.isspace() for c in key):
        raise ValueError("Expected one OpenAI API key without whitespace")
    body = {
        "model": MODEL, "reasoning": {"effort": EFFORT}, "store": False,
        "input": [{"role": "developer", "content": system_prompt},
                  {"role": "user", "content": prompt}],
        "max_output_tokens": 65536,
    }
    t0 = time.monotonic()
    for attempt in range(1, 6):
        try:
            out = _post(body, key)
            break
        except urllib.error.HTTPError as exc:
            # Authentication failures may echo key fragments. Never log the error body.
            try:
                code = json.loads(exc.read()).get("error", {}).get("code")
            except (ValueError, AttributeError):
                code = None
            if code == "insufficient_quota":
                raise RuntimeError("OpenAI API quota exhausted") from None
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 5:
                raise RuntimeError(f"OpenAI HTTP {exc.code} (request {exc.headers.get('x-request-id')})") from None
            delay = 60 if exc.code == 429 else 5 * 2 ** (attempt - 1)
            reason = f"HTTP {exc.code}"
        except urllib.error.URLError as exc:
            # A reset during the TLS handshake has no HTTP response. Do not
            # retry permanent failures such as certificate validation errors.
            transient = isinstance(exc.reason, (ConnectionError, TimeoutError)) or (
                isinstance(exc.reason, socket.gaierror) and exc.reason.errno == socket.EAI_AGAIN
            )
            if not transient or attempt == 5:
                raise
            reason = type(exc.reason).__name__
            delay = 5 * 2 ** (attempt - 1)
        print(f"OpenAI {reason} on attempt {attempt}, retrying in {delay}s", flush=True)
        time.sleep(delay)

    text = "".join(part["text"] for item in out["output"] if item["type"] == "message"
                   for part in item["content"] if part["type"] == "output_text")
    status = out["status"]
    if status not in ("completed", "incomplete"):
        raise RuntimeError(f"OpenAI response {out['id']} ended with status {status}")
    # A refusal or a truncated answer still consumes a round. Let the normal parser
    # classify the text, including an empty response, without requesting a replacement.
    counts = out["usage"]
    details = counts.get("input_tokens_details") or {}
    cached = details.get("cached_tokens", 0)
    written = details.get("cache_write_tokens", 0)
    ordinary = counts["input_tokens"] - cached - written
    usage = {
        "input_tokens": ordinary, "cache_read_input_tokens": cached,
        "cache_creation_input_tokens": written, "output_tokens": counts["output_tokens"],
        "thinking_tokens": (counts.get("output_tokens_details") or {}).get("reasoning_tokens", 0),
    }
    # Standard short-context rates, default 30m cache, USD per million tokens.
    # https://developers.openai.com/api/docs/models/gpt-6.2-astra
    cost = (8 * ordinary + 0.40 * cached + 10 * written + 40 * counts["output_tokens"]) / 1e6
    return {"text": text, "models": [out["model"]], "usage": usage,
            "wall_s": time.monotonic() - t0, "attempts": attempt, "num_turns": 1,
            "stop_reason": (out.get("incomplete_details") or {}).get("reason", status),
            "cost_usd": round(cost, 7), "response_id": out["id"]}
