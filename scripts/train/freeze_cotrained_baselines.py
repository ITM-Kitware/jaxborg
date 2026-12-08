"""Freeze completed, matching unaligned cotraining baselines without new rollouts."""

import argparse
import os
from pathlib import Path

from jaxborg.alignment_config import resolve_reference_seed
from jaxborg.alignment_reference import write_cotrained_baseline_manifest
from jaxborg.recipe import load


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    default_exp_dir = os.environ.get("JAXBORG_EXP_DIR")
    parser.add_argument(
        "--exp-dir",
        type=Path,
        default=default_exp_dir,
        required=not default_exp_dir,
        help="Baseline experiment directory; defaults to JAXBORG_EXP_DIR when set",
    )
    parser.add_argument(
        "--reference-dir", type=Path, help="Manifest output directory; defaults to EXP_DIR/references/cotrained"
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 200])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--skip-incomplete",
        action="store_true",
        help="Report PENDING when a final model or its final recipe sidecar is missing.",
    )
    args = parser.parse_args(argv)
    exp_dir = args.exp_dir.expanduser().resolve()
    reference_dir = (args.reference_dir or exp_dir / "references" / "cotrained").expanduser().resolve()
    completed = pending = 0
    status = "PLAN" if args.dry_run else "FROZEN"
    for model, algorithm in (("mappo", "mappo"), ("lstm", "ippo")):
        for diversity in ("", "_env_diversity"):
            recipe = load(f"cotraining_{model}{diversity}_alignment_constraint_adaptive_c")
            for seed in args.seeds:
                tag = f"cotraining_{model}{diversity}_unaligned_seed{seed}"
                baseline = exp_dir / f"{algorithm}_jax" / tag / f"model_{tag}.safetensors"
                sidecars = [baseline.with_name(f"recipe_{tag}.{extension}") for extension in ("yaml", "yml")]
                missing = []
                if not baseline.is_file():
                    missing.append(str(baseline))
                if not any(path.is_file() for path in sidecars):
                    missing.append(str(sidecars[0]))
                if missing:
                    message = f"{tag}: missing final artifact(s): {', '.join(missing)}"
                    if not args.skip_incomplete:
                        parser.error(f"{message}; use --skip-incomplete to report unfinished runs and continue")
                    print(f"PENDING {message}", flush=True)
                    pending += 1
                    continue
                run_recipe = resolve_reference_seed(recipe, seed, reference_manifest=reference_dir / f"{tag}.yaml")
                output, manifest = write_cotrained_baseline_manifest(run_recipe, baseline, seed, dry_run=args.dry_run)
                score = manifest["baseline"]["expected_return"]
                print(f"{status} {tag}: R0={score:.6f} -> {output}", flush=True)
                completed += 1
    print(f"{status}: {completed} manifest(s); PENDING: {pending} baseline(s)", flush=True)


if __name__ == "__main__":
    main()
