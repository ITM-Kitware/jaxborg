"""Rebuild the matched per-policy Blue return and branch-usage summary."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
DESIGN = json.loads((HERE / "protocol.json").read_text())["extensions"]["blue_hierarchy"]["values"]


def reconstruct(root):
    result = {}
    for seed in DESIGN["training_seeds"]:
        arms = {}
        for condition in DESIGN["conditions"]:
            token = f"{condition}-{seed}"
            training = root / "train" / token
            test = root / "evaluate" / token
            evaluated = json.loads((test / "evaluation.json").read_text())
            trained = json.loads((training / "training.json").read_text())
            checkpoint = training / "final.safetensors"
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            if (
                trained["steps"] != DESIGN["environment_steps_per_policy"]
                or trained["checkpoint_sha256"] != digest
                or evaluated["checkpoint_sha256"] != digest
                or evaluated["condition"] != condition
                or evaluated["seed"] != seed
            ):
                raise ValueError(f"Inconsistent evidence for {token}")
            episodes = evaluated["episodes"]
            if [row["seed"] for row in episodes] != DESIGN["evaluation_seeds"]:
                raise ValueError(f"Incorrect held-out cohort for {token}")
            arms[condition] = {
                "mean_return": statistics.mean(row["return"] for row in episodes),
                "recovery_decision_share": sum(row["recovery_decisions"] for row in episodes)
                / sum(row["idle_decisions"] for row in episodes),
                "training_run": trained["run_id"],
                "evaluation_run": evaluated["run_id"],
            }
        reference = arms["flat"]["mean_return"]
        for row in arms.values():
            row["mean_minus_flat"] = row["mean_return"] - reference
        result[str(seed)] = arms
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(reconstruct(args.root), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
