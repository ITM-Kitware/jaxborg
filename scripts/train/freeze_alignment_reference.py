"""Freeze a calibrated baseline and reference Red pool for constrained alignment."""

import argparse
from pathlib import Path

from jaxborg.alignment_config import alignment_settings
from jaxborg.alignment_reference import load_reference_manifest, select_calibration_topologies, write_reference_manifest
from jaxborg.recipe import load, team_recipe, train_variant
from jaxborg.topology_banks import materialize_topology_bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--baseline", required=True, help="Architecture-matched Blue policy bundle used to measure R0")
    parser.add_argument("--reference-red", action="append", required=True, help="Frozen Red bundle; repeat for a pool")
    parser.add_argument(
        "--weight", action="append", type=float, help="One positive weight per Red; defaults to uniform"
    )
    parser.add_argument("--reference-return", required=True, type=float, help="Measured mean default episode return R0")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    recipe = load(args.recipe)
    settings = alignment_settings(recipe)
    if settings is not None and settings.reference_opponent != "learned":
        parser.error("FSM constraints reuse saved baselines via scripts.train.freeze_blue_fsm_baselines")
    bank = materialize_topology_bank(recipe["train"], scope="train", repo_root=Path(__file__).resolve().parents[2])
    variant = train_variant(recipe)
    calibration_bank = select_calibration_topologies(bank, settings.calibration_topology_count if settings else None)
    write_reference_manifest(
        args.output,
        baseline=args.baseline,
        reds=args.reference_red,
        weights=args.weight or [1.0] * len(args.reference_red),
        expected_return=args.reference_return,
        variant=variant,
        topology_bank=bank,
        calibration_topology_bank=calibration_bank,
    )
    load_reference_manifest(
        args.output,
        variant=variant,
        topology_bank=bank,
        blue_arch=team_recipe(recipe, "blue")["arch"],
        calibration_topology_bank=calibration_bank,
    )
    print(f"Frozen reference manifest: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
