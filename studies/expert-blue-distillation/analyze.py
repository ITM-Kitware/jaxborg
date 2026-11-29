"""Rebuild paired closed-loop native Blue return on the declared test streams."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def reconstruct(root):
    design = json.loads((HERE / "protocol.json").read_text())
    fit = root / "fit/model"
    result = {}
    scores = {}
    layouts = {}
    stage = design["evaluation_attempt"]
    for arm in design["conditions"]:
        if arm == "released":
            digest = None
        else:
            digest = hashlib.sha256((fit / f"{arm}.npz").read_bytes()).hexdigest()
        returns = []
        for seed in design["test_seeds"]:
            row = json.loads((root / stage / arm / str(seed) / "summary.json").read_text())
            if row["label"] != arm or row["seed"] != seed or row["model_sha256"] != digest:
                raise ValueError(f"Wrong outcome for {arm}/{seed}")
            if len(row["returns"]) != design["episodes_per_stream"] or not all(map(math.isfinite, row["returns"])):
                raise ValueError(f"Incomplete outcome for {arm}/{seed}")
            expected_seeds = [
                seed + index * design["evaluation_reset_stride"] for index in range(design["episodes_per_stream"])
            ]
            fingerprint = row["initial_layout_fingerprints"]
            if row["layout_seeds"] != expected_seeds or len(fingerprint) != len(expected_seeds):
                raise ValueError(f"Unverified initial layouts in {arm}/{seed}")
            if layouts.setdefault(seed, fingerprint) != fingerprint:
                raise ValueError(f"Initial layouts differ across arms at {arm}/{seed}")
            returns.extend(row["returns"])
        scores[arm] = returns
        result[arm] = {"episodes": len(returns), "mean_return": statistics.mean(returns)}
    for arm in ("soft", "sampled"):
        pairs = list(zip(scores[arm], scores["released"], strict=True))
        result[arm]["paired_gap_to_released"] = statistics.mean(value - reference for value, reference in pairs)
    result["soft_minus_sampled"] = statistics.mean(
        left - right for left, right in zip(scores["soft"], scores["sampled"], strict=True)
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(reconstruct(args.root), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
