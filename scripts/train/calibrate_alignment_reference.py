"""Calibrate a seed-matched unaligned Blue baseline against a frozen Red pool."""

import argparse

from jaxborg.alignment_calibration import calibrate_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--reference-red", action="append", required=True)
    parser.add_argument("--training-seed", type=int, required=True)
    parser.add_argument("--reference-manifest", help="Output manifest path; overrides the recipe and supports {seed}")
    parser.add_argument("--calibration-seed", type=int, default=30000)
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    calibrate_reference(
        args.recipe,
        args.baseline,
        args.reference_red,
        args.training_seed,
        batches=args.batches,
        calibration_seed=args.calibration_seed,
        dry_run=args.dry_run,
        reference_manifest=args.reference_manifest,
    )


if __name__ == "__main__":
    main()
