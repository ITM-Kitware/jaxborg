"""Reuse completed, matching unaligned FSM training scores without new rollouts."""

import argparse
import os
from pathlib import Path

from jaxborg.alignment_config import resolve_reference_seed
from jaxborg.alignment_reference import write_fsm_baseline_manifest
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
        "--reference-dir", type=Path, help="Manifest output directory; defaults to EXP_DIR/references/fsm"
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 200])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    exp_dir = args.exp_dir.expanduser().resolve()
    reference_dir = (args.reference_dir or exp_dir / "references" / "fsm").expanduser().resolve()
    for model, algorithm in (("mappo", "mappo"), ("lstm", "ippo")):
        for diversity in ("", "_env_diversity"):
            recipe = load(f"blue_{model}{diversity}_alignment_constraint_adaptive_c")
            for seed in args.seeds:
                tag = f"blue_{model}{diversity}_unaligned_seed{seed}"
                baseline = exp_dir / f"{algorithm}_jax" / tag / f"model_{tag}.safetensors"
                run_recipe = resolve_reference_seed(recipe, seed, reference_manifest=reference_dir / f"{tag}.yaml")
                output, manifest = write_fsm_baseline_manifest(run_recipe, baseline, seed, dry_run=args.dry_run)
                score = manifest["baseline"]["expected_return"]
                print(f"{'PLAN' if args.dry_run else 'FROZEN'} {tag}: R0={score:.6f} -> {output}", flush=True)


if __name__ == "__main__":
    main()
