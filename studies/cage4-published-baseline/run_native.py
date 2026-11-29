"""Evaluate the released H-MARL Expert Blue checkpoint with its original evaluator."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import random
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def pinned_checkout(path, revision):
    head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain"], text=True)
    if head != revision or dirty:
        raise ValueError(f"Expected a clean checkout at {revision}: {path}")


def checkpoint_digests(checkpoint):
    files = sorted(checkpoint.glob("policies/*/policy_state.pkl")) + [checkpoint / "algorithm_state.pkl"]
    if len(files) != 16:
        raise ValueError("Expected 15 released policy files and the algorithm state")
    sha256 = {}
    md5 = []
    for path in files:
        data = path.read_bytes()
        sha256[str(path.relative_to(checkpoint))] = hashlib.sha256(data).hexdigest()
        md5.append(hashlib.md5(data, usedforsecurity=False).hexdigest())
    aggregate = "\n".join(sorted(md5)) + "\n"
    return hashlib.md5(aggregate.encode(), usedforsecurity=False).hexdigest(), sha256


def evaluate(args, stage):
    import numpy as np
    import torch

    sys.path.insert(0, str(args.cyborg))
    from CybORG import CybORG

    if not Path(sys.modules[CybORG.__module__].__file__).resolve().is_relative_to(args.cyborg):
        raise ValueError("CybORG import differs from the pinned checkout")

    source = args.hmarl / "h-marl-3policy"
    sys.path.insert(0, str(source / "subpolicies"))
    os.chdir(source)
    import evaluation

    seed = stage["seed"]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    submission = evaluation.load_submission(str(source / "subpolicies"))
    episode_returns = []

    def capture_episode_returns(values):
        # The released evaluator calls stdev once, on the complete vector of episode returns.
        if episode_returns or len(values) != stage["episodes"]:
            raise ValueError("Unexpected input to the released evaluator's aggregate")
        episode_returns.extend(map(float, values))
        return statistics.stdev(values)

    evaluation.stdev = capture_episode_returns
    evaluation.run_evaluation(submission, str(args.output), max_eps=stage["episodes"], write_to_file=False, seed=seed)
    if len(episode_returns) != stage["episodes"] or not all(map(math.isfinite, episode_returns)):
        raise ValueError("Released evaluator did not return the full designated cohort")
    return episode_returns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hmarl", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--cyborg", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--output", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--stage", choices=("smoke", "formal"), required=True)
    parser.add_argument("--stream", type=int, default=0, help="designated formal evaluator seed")
    args = parser.parse_args()
    contract = json.loads((HERE / "protocol.json").read_text())["native"]
    stage = contract["smoke"]
    if args.stage == "formal":
        formal = contract["formal"]
        if args.stream not in formal["seeds"]:
            parser.error("formal stream is absent from the protocol")
        stage = {"seed": args.stream, "episodes": formal["episodes_per_seed"]}
    pinned_checkout(args.hmarl, contract["revision"])
    pinned_checkout(args.cyborg, contract["cyborg_revision"])
    checkpoint = args.hmarl / "h-marl-3policy/saved_policies/sub/iter_49"
    checkpoint_md5, weights = checkpoint_digests(checkpoint)
    if checkpoint_md5 != contract["checkpoint_md5_of_sorted_md5s"]:
        raise ValueError("Released checkpoint digest differs from the independent audit")
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("The native compatibility evaluation requires PYTHONHASHSEED=0 before Python starts")
    args.output.mkdir(parents=True)
    provenance = {
        "stage": args.stage,
        "seed": stage["seed"],
        "episodes_planned": stage["episodes"],
        "policy_revision": contract["revision"],
        "cyborg_revision": contract["cyborg_revision"],
        "checkpoint_md5": checkpoint_md5,
        "checkpoint_files_sha256": weights,
        "protocol_sha256": hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": sys.version,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("CybORG", "torch", "numpy", "ray", "pyarrow", "gymnasium")
        },
    }
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    episode_returns = evaluate(args, stage)
    returns_path = args.output / "episodes.csv"
    with returns_path.open("x", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("episode", "return"))
        writer.writerows(enumerate(episode_returns))
    summary = {
        "episodes": len(episode_returns),
        "mean": statistics.mean(episode_returns),
        "episode_sd": statistics.stdev(episode_returns),
        "episodes_sha256": hashlib.sha256(returns_path.read_bytes()).hexdigest(),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
