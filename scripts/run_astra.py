"""Extend the original five paired Astra R3/R4 seeds to all eight Gemini seeds."""
from __future__ import annotations

import argparse
import fcntl
import getpass
import json
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_astra import analyze, compare_gemini  # noqa: E402
from scripts.astra_log import write_log  # noqa: E402
from scripts.verify_gemini_runs import verify_folder  # noqa: E402
from src import astra, data, editor  # noqa: E402

SEEDS = list(range(8))
ARCHES = ("deepmlp", "attn640")
STARTS = (("llm_from_init", "theta0.npz", 3), ("llm_after_num", "num_only.npz", 2))


def prepare(arch: str, d: dict, results: Path) -> tuple[Path, list]:
    """Pair on the actual saved weights, including any platform-specific rounding."""
    source = ROOT / "results" / f"ext_scale_{arch}_gemini-4-neon"
    cfg = json.loads((source / "config.json").read_text())
    if (cfg["arch"] != arch or cfg["seeds"] != SEEDS or cfg["tools"] or cfg["mask_names"]
            or (cfg["k_init"], cfg["k_post"], cfg["editor_thinking"]) != (3, 2, astra.EFFORT)):
        raise ValueError(f"Unexpected Gemini protocol in {source}")
    cfg.update(seeds=SEEDS, editor="astra", editor_model=astra.MODEL, starting_checkpoints=source.name)
    original = results / f"ext_scale_{arch}_{astra.MODEL}"
    previous = json.loads((original / "config.json").read_text())
    if previous != {**cfg, "seeds": SEEDS[:5]}:
        raise ValueError(f"Incompatible five-seed run in {original}")
    folder = results / f"{original.name}_n8"
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / "config.json"
    if config.exists():
        if json.loads(config.read_text()) != cfg:
            raise ValueError(f"Different existing experiment in {folder}")
    elif any(folder.iterdir()):
        raise ValueError(f"Missing configuration in nonempty folder {folder}")
    else:
        config.write_text(json.dumps(cfg, indent=2) + "\n")

    jobs = []
    for seed in SEEDS:
        sd = folder / f"seed{seed}"
        if seed in previous["seeds"] and not sd.exists():
            shutil.copytree(original / sd.name, sd)
        sd.mkdir(exist_ok=True)
        ref = source / sd.name
        for name, filename, k in STARTS:
            if seed in previous["seeds"]:
                for i in range(1, k + 1):
                    record = sd / name / f"round{i:02d}.json"
                    if record.read_bytes() != (original / sd.name / name / record.name).read_bytes():
                        raise ValueError(f"Different saved Astra round in {record}")
            path = sd / filename
            if not path.exists():
                shutil.copyfile(ref / filename, path)
            if path.read_bytes() != (ref / filename).read_bytes():
                raise ValueError(f"Starting checkpoint differs from Gemini in {path}")
            with np.load(path) as saved:
                params = dict(saved)
            prompt = editor.build_prompt(params, d, 1, k, [], arch=arch)
            if prompt != (ref / name / "round01_prompt.txt").read_text():
                raise ValueError(f"First prompt differs from Gemini for {sd}/{name}")
            jobs.append((sd / name, params, k))
    return folder, jobs


def run(results: Path, prepare_only: bool = False) -> None:
    d = data.load()
    protocol = json.loads((ROOT / "protocol.json").read_text())
    plans = {arch: prepare(arch, d, results) for arch in ARCHES}
    remaining = sum(not (path / f"round{i:02d}.json").exists()
                    for _, jobs in plans.values() for path, _, k in jobs for i in range(1, k + 1))
    total = sum(k for _, jobs in plans.values() for _, _, k in jobs)
    print(f"{astra.MODEL} {astra.EFFORT}  R3 + R4  seeds 0–7  {remaining}/{total} rounds remaining")
    print("All 32 starting prompts match Gemini.", flush=True)
    def log(message):
        print(message, flush=True)
        if results == ROOT / "results":
            write_log()
    if prepare_only:
        return

    key = None
    if remaining:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            # Keep the prompt in order with the progress lines when output is piped to tee.
            # getpass still reads the secret directly from the terminal with echo disabled.
            key = getpass.getpass("OpenAI API key (hidden, used only for this run): ",
                                  stream=sys.stdout).strip()
        if not key:
            raise SystemExit("No key entered. No requests sent.")

    spent = 0.0
    for arch, (folder, jobs) in plans.items():
        print(f"{arch} → {folder}", flush=True)
        for path, params, k in jobs:
            print(f"{arch} {path.parent.name}/{path.name}", flush=True)
            _, records = editor.run_trajectory(
                params, d, k, path, arch=arch, editor="astra", astra_key=key,
                log=log,
            )
            spent += sum(r["cost_usd"] for r in records)
        check = verify_folder(folder, d, protocol)
        if check["failures"] or check["rounds"] != sum(k for _, _, k in jobs) or check["trajectories"] != len(jobs):
            raise RuntimeError(f"Replay failed for {arch}: {check}")
        print(f"Verified {check['rounds']} rounds for {arch}. Estimated cumulative API cost ${spent:.2f}", flush=True)
        analyze(folder)
    if results == ROOT / "results":
        compare_gemini([folder for folder, jobs in plans.values()],
                       ROOT / "logs/astra_r3_r4_n8_comparison.csv")
    print("Complete. See summary.csv and summary_with_test.json in each output folder.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="check inputs and stage starts without API calls")
    args = parser.parse_args()
    # Prevent two local launches from paying for the same pending round.
    with open(__file__) as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("An Astra replication is already running.") from None
        try:
            run(ROOT / "results", args.prepare)
        finally:
            print(write_log(), flush=True)


if __name__ == "__main__":
    main()
