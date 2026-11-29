"""Verify the formal evaluator streams and rebuild the native baseline."""

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOOTSTRAP_SEED = 231026
BOOTSTRAP_RESAMPLES = 10_000


def checked_stream(root, seed, episode_count, contract, protocol_hash, runner_hash):
    stream = root / f"native-seed-{seed}"
    provenance = json.loads((stream / "provenance.json").read_text())
    identity = {
        "stage": "formal",
        "seed": seed,
        "episodes_planned": episode_count,
        "policy_revision": contract["revision"],
        "cyborg_revision": contract["cyborg_revision"],
        "checkpoint_md5": contract["checkpoint_md5_of_sorted_md5s"],
        "protocol_sha256": protocol_hash,
        "runner_sha256": runner_hash,
    }
    for name, value in identity.items():
        if provenance[name] != value:
            raise ValueError(f"{stream}: unexpected {name}")
    csv_path = stream / "episodes.csv"
    summary = json.loads((stream / "summary.json").read_text())
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != summary["episodes_sha256"]:
        raise ValueError(f"{stream}: episode digest mismatch")
    with csv_path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    returns = [float(row["return"]) for row in rows]
    if [int(row["episode"]) for row in rows] != list(range(episode_count)) or not all(map(math.isfinite, returns)):
        raise ValueError(f"{stream}: incomplete or invalid returns")
    if (
        len(returns) != summary["episodes"]
        or not math.isclose(statistics.mean(returns), summary["mean"], rel_tol=0, abs_tol=1e-12)
        or not math.isclose(statistics.stdev(returns), summary["episode_sd"], rel_tol=0, abs_tol=1e-12)
    ):
        raise ValueError(f"{stream}: episode scores differ from the stored summary")
    return returns


def reconstruct(root):
    protocol = (HERE / "protocol.json").read_bytes()
    protocol_hash = hashlib.sha256(protocol).hexdigest()
    runner_hash = hashlib.sha256((HERE / "run_native.py").read_bytes()).hexdigest()
    contract = json.loads(protocol)["native"]
    design = contract["formal"]
    streams = {
        seed: checked_stream(root, seed, design["episodes_per_seed"], contract, protocol_hash, runner_hash)
        for seed in design["seeds"]
    }
    scores = [score for stream in streams.values() for score in stream]
    stream_means = [statistics.mean(stream) for stream in streams.values()]
    rng = random.Random(BOOTSTRAP_SEED)
    draws = sorted(statistics.mean(rng.choices(stream_means, k=len(stream_means))) for _ in range(BOOTSTRAP_RESAMPLES))
    percentiles = statistics.quantiles(draws, n=1000, method="inclusive")
    return {
        "streams": len(streams),
        "episodes": len(scores),
        "mean": statistics.mean(scores),
        "episode_sd": statistics.stdev(scores),
        "difference_from_paper": statistics.mean(scores) - contract["paper_mean"],
        "stream_bootstrap_95": [percentiles[24], percentiles[974]],
        "stream_means": dict(zip(streams, stream_means, strict=True)),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--output", type=Path, help="write a new JSON report")
    args = parser.parse_args()
    result = json.dumps(reconstruct(args.evidence), indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as output:
            output.write(result)
    print(result, end="")


if __name__ == "__main__":
    main()
