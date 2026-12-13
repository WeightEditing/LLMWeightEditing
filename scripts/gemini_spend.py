"""Money spent on Gemini editor calls, from the saved round records.

Scans every roundNN.json under the given folders (default: results/) whose editor_model is a
Gemini model, and sums cost_usd. Rounds recorded before cost tracking existed (cost_usd null) are
priced from their saved token counts with src.editor.GEMINI_PRICES. That is exact for the attempt
that produced the patch, but misses tokens from failed attempts, which were not recorded then.

usage: python scripts/gemini_spend.py [folder ...]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.editor import gemini_cost_usd  # noqa: E402


def round_cost(rec: dict, mtime_day: str) -> tuple[float | None, str]:
    if rec.get("cost_usd") is not None:
        return rec["cost_usd"], "recorded"
    u = rec.get("usage") or {}
    if not u:
        return None, "no usage recorded"
    um = {"promptTokenCount": u.get("input_tokens") or 0,
          "cachedContentTokenCount": u.get("cache_read_input_tokens") or 0,
          "candidatesTokenCount": u.get("output_tokens") or 0}  # output_tokens already includes thinking
    c = gemini_cost_usd(rec["editor_model"], um, day=mtime_day)
    return c, ("from tokens" if c is not None else "unpriced model")


def main():
    import time
    folders = [Path(a) for a in sys.argv[1:]] or [ROOT / "results"]
    by_dir = defaultdict(lambda: [0.0, 0, 0, set()])  # usd, rounds, unpriced rounds, sources
    for folder in folders:
        for f in sorted(folder.rglob("round[0-9][0-9].json")):
            rec = json.load(open(f))
            if not str(rec.get("editor_model", "")).startswith("gemini"):
                continue
            day = time.strftime("%Y-%m-%d", time.localtime(f.stat().st_mtime))
            c, src = round_cost(rec, day)
            d = by_dir[(str(f.parent.relative_to(folder.parent) if folder.parent in f.parents else f.parent),
                        rec["editor_model"], rec.get("editor_effort"))]
            d[1] += 1
            d[3].add(src)
            if c is None:
                d[2] += 1
            else:
                d[0] += c
    total = 0.0
    print(f"{'trajectory':60s} {'model':18s} {'think':6s} {'rounds':>6s} {'USD':>9s}  basis")
    for (path, model, think), (usd, n, unpriced, srcs) in sorted(by_dir.items()):
        total += usd
        note = ", ".join(sorted(srcs)) + (f"; {unpriced} round(s) without a cost" if unpriced else "")
        print(f"{path:60s} {model:18s} {str(think):6s} {n:6d} {usd:9.4f}  {note}")
    print(f"{'TOTAL':60s} {'':18s} {'':6s} {sum(v[1] for v in by_dir.values()):6d} {total:9.4f}")


if __name__ == "__main__":
    main()
