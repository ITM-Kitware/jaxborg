"""Rebuild the completed historical comparison from individual episode records."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

COMPONENTS = ("ria_reward", "lwf_reward", "asf_reward", "action_cost")
BACKENDS = {"native": "cyborg", "jax": "jax"}


def read_json(path, expected_digest=None):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return json.loads(data), digest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_episode(root, side, variant, case, contract):
    path = root / "episodes" / side / variant / f"{case['case_id']}.json"
    row, digest = read_json(path)
    identity = {
        "case_id": case["case_id"],
        "env_seed": case["env_seed"],
        "policy_seed": case["policy_seed"],
        "checkpoint_sha256": contract["checkpoint_sha256"],
        "variant": variant,
        "backend": BACKENDS[side],
        "deterministic": False,
        "n_steps": contract["transitions"],
    }
    if side == "jax":
        identity["dynamics_seed"] = case["dynamics_seed"]
        identity["initial_observation_check"] = "matched"
    for field, value in identity.items():
        require(row.get(field) == value, f"{path}: unexpected {field}")
    steps = row["per_step_returns"]
    require(len(steps) == contract["transitions"], f"{path}: incomplete return sequence")
    require(set(row["component_returns"]) == set(COMPONENTS), f"{path}: unexpected reward components")
    require(math.isclose(math.fsum(steps), row["total_return"]), f"{path}: return differs from step sum")
    require(
        math.isclose(math.fsum(row["component_returns"].values()), row["total_return"]),
        f"{path}: return differs from component sum",
    )
    require(math.isclose(math.fsum(steps[:-1]), row["penultimate_return"]), f"{path}: penultimate sum differs")
    return row, digest


def reconstruct(root, contract_path):
    contract, _ = read_json(contract_path)
    original, _ = read_json(root / "protocol.json", contract["protocol_sha256"])
    cases, _ = read_json(root / "cases.json", contract["cases_sha256"])
    require(original["source_sha"] == contract["source_revision"], "Unexpected evaluation revision")
    count = contract["episodes_per_side_per_variant"]
    ids = {case["case_id"] for case in cases}
    require(len(cases) == len(ids) == count, "Unexpected case ledger size")
    for variant in contract["variants"]:
        for side in BACKENDS:
            directory = root / "episodes" / side / variant
            require({path.stem for path in directory.glob("*.json")} == ids, f"Episode set differs in {directory}")
        fingerprints = set()
        for case in cases:
            native, native_hash = read_episode(root, "native", variant, case, contract)
            jax, jax_hash = read_episode(root, "jax", variant, case, contract)
            fingerprint = native["topology_fingerprint"]
            require(fingerprint == jax["topology_fingerprint"], f"{case['case_id']}: unmatched topology")
            require(fingerprint not in fingerprints, f"{case['case_id']}: repeated topology")
            fingerprints.add(fingerprint)
            yield {
                "variant": variant,
                "case_id": case["case_id"],
                "env_seed": case["env_seed"],
                "policy_seed": case["policy_seed"],
                "topology_fingerprint": fingerprint,
                "native_episode_sha256": native_hash,
                "jax_episode_sha256": jax_hash,
                "native": native["total_return"],
                "jax": jax["total_return"],
                "gap": jax["total_return"] - native["total_return"],
                "gap_499": jax["penultimate_return"] - native["penultimate_return"],
                **{name: jax["component_returns"][name] - native["component_returns"][name] for name in COMPONENTS},
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("--contract", type=Path, required=True, help="Resolved comparison contract")
    parser.add_argument("--selection", type=Path, help="write the verified pairs and source hashes to a new CSV")
    args = parser.parse_args()
    rows = list(reconstruct(args.attempt, args.contract))
    if args.selection:
        with args.selection.open("x", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for variant in dict.fromkeys(row["variant"] for row in rows):
        selected = [row for row in rows if row["variant"] == variant]
        cols = ("native", "jax", "gap", "gap_499", *COMPONENTS)
        print(f"{variant} pairs={len(selected)}")
        print("  " + ", ".join(f"{name}={statistics.mean(row[name] for row in selected):+.2f}" for name in cols))


if __name__ == "__main__":
    main()
