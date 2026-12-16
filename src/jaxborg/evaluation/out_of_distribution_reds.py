"""Evaluate one trained Blue bundle against out-of-distribution Reds in native CybORG."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from jaxborg._vendor.multi_adversary_cage4 import COMMIT, REPOSITORY
from jaxborg.evaluation.cyborg_red_dispatch import cyborg_red_class
from jaxborg.evaluation.scripted_red import (
    ScriptedRedEvalSettings,
    evaluate_native_reds,
    native_red_parser,
    parse_seeds,
    run_native_red_cli,
)
from jaxborg.scenarios.cc4.cyborg_multi_adversary import OOD_AGENTS
from jaxborg.scenarios.cc4.game_variant import GameVariant

OOD_REDS = tuple(OOD_AGENTS)
SUPPORTED_REDS = (*OOD_REDS, "fsm", "sleep")
SCHEDULE_ADAPTERS = ("switching_impacter", "switching_intermittent")
RELEASED_REDS = tuple(red for red in OOD_REDS if red not in SCHEDULE_ADAPTERS)
DEFAULT_NAME = "out-of-distribution-reds"
_CLASS_NAMES = {cyborg_red_class(red).__name__.lower(): red for red in SUPPORTED_REDS}


def _canonical_name(name: str) -> str:
    key = name.strip().lower()
    return _CLASS_NAMES.get(key, key)


@dataclass(frozen=True)
class OutOfDistributionSettings(ScriptedRedEvalSettings):
    suite = "out_of_distribution_reds"
    supported_reds = SUPPORTED_REDS
    reds: tuple[str, ...] = OOD_REDS
    episode_length: int | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.episode_length is not None and self.episode_length < 1:
            raise ValueError("episode_length must be positive")

    def variant_for(self, base: GameVariant, red: str) -> GameVariant:
        if base.blue_block_policy != "cc4":
            raise ValueError("Native CybORG evaluation requires the cc4 Blue action mask")
        # Change only the opponent. Every row, including optional controls,
        # uses the same sidecar scenario, Blue observations and reward settings.
        return replace(base, red_agent=red, num_steps=self.episode_length or base.num_steps)


def evaluate_out_of_distribution_reds(
    model_path: str | Path,
    *,
    reds: Sequence[str] = OOD_REDS,
    seeds: str | int | Sequence[int] = "1000-1009",
    episodes_per_seed: int = 1,
    episode_length: int | None = None,
    deterministic: bool = False,
    workers: int = 1,
    progress: bool = False,
    eval_name: str = DEFAULT_NAME,
) -> list[dict[str, Any]]:
    """Return one JSONL-compatible result per opponent. No file or MLflow writes."""
    if isinstance(reds, str):
        reds = (reds,)
    settings = OutOfDistributionSettings(
        reds=tuple(_canonical_name(red) for red in reds),
        seeds=parse_seeds(seeds),
        episodes_per_seed=episodes_per_seed,
        episode_length=episode_length,
        deterministic=deterministic,
        workers=workers,
    )
    rows = evaluate_native_reds(model_path, settings, progress=progress, eval_name=eval_name)
    for row in rows:
        red = row["eval_red"]
        cls = cyborg_red_class(red)
        row["red_class"] = cls.__name__
        if red in SCHEDULE_ADAPTERS:
            row["red_source"] = "paper_schedule"
        elif cls.__module__.startswith("CybORG."):
            row["red_source"] = "cyborg"
        else:
            row["red_source"] = "multi_adversary_cage4"
        if row["red_source"] != "cyborg":
            row["multi_adversary_commit"] = COMMIT
            row["multi_adversary_repository"] = REPOSITORY
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = native_red_parser(__doc__, default_name=DEFAULT_NAME)
    parser.add_argument("--episode-length", type=int, help="Override the CC4 horizon for a short smoke run")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--reds",
        nargs="+",
        type=_canonical_name,
        choices=SUPPORTED_REDS,
        default=OOD_REDS,
        metavar="RED",
        help=f"Class names or keys: {', '.join(SUPPORTED_REDS)}. Defaults to all except fsm and sleep.",
    )
    group.add_argument(
        "--released-only",
        dest="reds",
        action="store_const",
        const=RELEASED_REDS,
        help="Run Discovery, Random and the 11 unmodified public agents, omitting two reconstructed schedules",
    )
    run_native_red_cli(parser.parse_args(argv), evaluate_out_of_distribution_reds)


if __name__ == "__main__":
    main()
