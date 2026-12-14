"""Build the R3/R4 event log from durable artifacts, including rounds before startup."""
from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import astra, editor  # noqa: E402

LOG = ROOT / "logs" / "astra_r3_r4"


def timestamp(path):
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="milliseconds")


def events(suffix):
    for arch in ("deepmlp", "attn640"):
        folder = ROOT / "results" / f"ext_scale_{arch}_{astra.MODEL}{suffix}"
        config = folder / "config.json"
        if not config.exists():
            continue
        cfg = json.loads(config.read_text())
        yield {"event": "setup", "utc": timestamp(config), "arch": arch, "config": cfg,
               "folder": str(folder.relative_to(ROOT)), "endpoint": astra.URL, "max_output_tokens": 65536,
               "developer": editor.SYSTEM_PROMPT, "store": False}
        for seed in cfg["seeds"]:
            for trajectory, k in (("llm_from_init", cfg["k_init"]), ("llm_after_num", cfg["k_post"])):
                td = folder / f"seed{seed}" / trajectory
                for i in range(1, k + 1):
                    base = td / f"round{i:02d}"
                    prompt = td / f"{base.name}_prompt.txt"
                    if not prompt.exists():
                        continue
                    info = {"arch": arch, "seed": seed, "trajectory": trajectory, "round": i, "K": k,
                            "base": str(base.relative_to(ROOT))}
                    yield {"event": "prompt", "utc": timestamp(prompt), **info}
                    record = base.with_suffix(".json")
                    if record.exists():
                        yield {"event": "round", "utc": timestamp(record), **info,
                               **json.loads(record.read_text())}
        summary = folder / "summary_with_test.json"
        csv = folder / "summary.csv"
        if summary.exists() and csv.exists() and csv.stat().st_size:
            result = json.loads(summary.read_text())
            yield {"event": "analysis", "arch": arch, "utc": timestamp(csv),
                   "summary": str(summary.relative_to(ROOT)), "matched": result["aggregate"]["2"]}


def describe(e):
    if e["event"] == "setup":
        return f"{e['arch']} configured {json.dumps(e['config'])}"
    if e["event"] == "analysis":
        scores = "  ".join(f"{name}={v['dev']['acc']['mean']:.4f}/{v['test']['acc']['mean']:.4f}"
                           for name, v in e["matched"].items())
        return f"{e['arch']} verified and scored, K=2 dev/test* {scores}  {e['summary']}"
    tag = f"{e['arch']}/seed{e['seed']}/{e['trajectory']} {e['round']}/{e['K']}"
    if e["event"] == "prompt":
        return f"{tag} prompt saved"
    u = e["usage"]
    tokens = u["input_tokens"] + u["cache_read_input_tokens"] + u["cache_creation_input_tokens"]
    return (f"{tag} {e['outcome']} CE {e['ce_before']:.6f} -> {e['ce_after']:.6f} "
            f"changed={e['n_params_changed']} attempts={e['attempts']} seconds={e['wall_s']:.2f} "
            f"in={tokens} out={u['output_tokens']} reasoning={u['thinking_tokens']} "
            f"USD={e['cost_usd']:.6f} {e['error'] or e['summary'] or ''}")


def write_log(suffix="_n8"):
    rows = sorted(events(suffix), key=lambda e: e["utc"])
    configs = [e["config"] for e in rows if e["event"] == "setup"]
    expected = sum(len(c["seeds"]) * (c["k_init"] + c["k_post"]) for c in configs)
    rounds = [e for e in rows if e["event"] == "round"]
    summaries = sum(e["event"] == "analysis" for e in rows)
    total = sum(e["cost_usd"] for e in rounds)
    status = f"{len(rounds)}/{expected} rounds, {summaries}/2 summaries, estimated USD {total:.6f}"
    lines = ["Astra R3/R4 | reconstructed from saved artifacts | file timestamps in UTC"]
    lines.extend(f"[{e['utc']}] {describe(e)}" for e in rows)
    lines.append(status)
    LOG.parent.mkdir(exist_ok=True)
    for ext, data in ((".log", lines), (".jsonl", [json.dumps(e) for e in rows])):
        path = LOG.with_name(LOG.name + suffix + ext)
        tmp = path.with_suffix(ext + ".tmp")
        tmp.write_text("\n".join(data) + "\n")
        tmp.replace(path)
    return status


def running():
    with open(ROOT / "scripts/run_astra.py") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="update until the active launcher exits")
    parser.add_argument("--five", action="store_true", help="rebuild the original five-seed logs")
    args = parser.parse_args()
    suffix = "" if args.five else "_n8"
    previous = None
    while args.watch and running():
        status = write_log(suffix)
        if status != previous:
            print(status, flush=True)
            previous = status
        time.sleep(2)
    print(write_log(suffix))
