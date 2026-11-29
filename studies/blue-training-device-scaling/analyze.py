"""Rebuild the device timing comparison using verified recorded updates."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from jaxborg.evaluation.capture_store import load_records  # noqa: E402


def report(evidence, device_count):
    arms = ("legacy-1", "mesh-1", "mesh-2")
    if device_count == 4:
        arms += ("mesh-4",)
    records = load_records(evidence)
    results = {}
    initial_hash = None
    training_config = None
    for arm in arms:
        attempts = [
            row
            for row in records
            if row["kind"] == "attempt" and row["trial_id"] == arm and row["status"] == "succeeded"
        ]
        if len(attempts) != 1:
            raise ValueError(f"Expected exactly one verified completed attempt for {arm}, found {len(attempts)}")
        attempt = attempts[0]
        artifacts = [row for row in records if row.get("producer_id") == attempt["id"]]
        initial = [row["sha256"] for row in artifacts if row.get("role") == "initial Blue checkpoint"]
        config = attempt["facts"]["resolved_config"]["value"]["config"]
        if len(initial) != 1:
            raise ValueError(f"{arm}: missing initial Blue parameters")
        if initial_hash is None:
            initial_hash = initial[0]
            training_config = config
        if initial[0] != initial_hash or config != training_config:
            raise ValueError(f"{arm}: initial parameters or PPO training configuration differs")
        timing = [row for row in artifacts if row.get("role") == "device timing summary"]
        if len(timing) != 1:
            raise ValueError(f"{arm}: missing unique timing artifact")
        row = json.loads((evidence / timing[0]["uri"]).read_text())
        updates = sorted(
            (
                json.loads((evidence / artifact["uri"]).read_text())
                for artifact in artifacts
                if artifact.get("role") == "training update observation"
            ),
            key=lambda observation: observation["update_idx"],
        )
        warm = [update["update_seconds"] for update in updates[1:]]
        if len(warm) != 5:
            raise ValueError(f"{arm}: expected one warm-up and five measured updates")
        rebuilt_sps = updates[0]["env_steps"] / statistics.median(warm)
        if (
            row["attempt_id"] != attempt["id"]
            or warm != row["warm_update_seconds"]
            or rebuilt_sps != row["warm_median_sps"]
        ):
            raise ValueError(f"{arm}: retained timing disagrees with recorded updates")
        results[arm] = row
    baseline = results["legacy-1"]["warm_median_sps"]
    return {
        "arms": {arm: {**row, "speedup_over_legacy": row["warm_median_sps"] / baseline} for arm, row in results.items()}
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--devices", type=int, choices=(2, 4), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = json.dumps(report(args.evidence, args.devices), indent=2) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(output)
    print(output, end="")


if __name__ == "__main__":
    main()
