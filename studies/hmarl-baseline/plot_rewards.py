"""Rebuild the matched Blue reward chart from the checked-in case rewards."""

import csv
from collections import defaultdict
from math import floor
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

RESULTS = Path(__file__).resolve().parent / "results"
TRAINED = ("aggressive-maps-42", "aggressive-maps-314", "cia_i-maps-100", "cia_i-maps-271")
DEFENDERS = (
    ("H-MARL Expert", ("H-MARL Expert",), "#527087"),
    ("H-MARL Meta", ("H-MARL Meta",), "#527087"),
    ("JAXborg Blue\n100 maps, one opponent", TRAINED, "#087A77"),
)


def load_means():
    scores = defaultdict(dict)
    with (RESULTS / "matched-blue-rewards.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            policy = row["policy"]
            key = (row["test_red"], row["map_seed"], row["episode_seed"])
            if key in scores[policy]:
                raise ValueError(f"Duplicate case for {policy}: {key}")
            scores[policy][key] = float(row["stock_blue_reward"])
    expected = {checkpoint for _, checkpoints, _ in DEFENDERS for checkpoint in checkpoints}
    if scores.keys() != expected:
        raise ValueError("The comparison must include all six checkpoints.")
    cases = scores["H-MARL Expert"].keys()
    if len(cases) != 320 or any(rows.keys() != cases for rows in scores.values()):
        raise ValueError("Each checkpoint must have the same 320 cases.")
    return sorted(
        (
            (label, mean(mean(scores[key].values()) for key in checkpoints), color)
            for label, checkpoints, color in DEFENDERS
        ),
        key=lambda item: item[1],
        reverse=True,
    )


def score_label(value, digits=0):
    return f"{value:,.{digits}f}".replace("-", "\N{MINUS SIGN}")


def plot(rows):
    ink, muted = "#182C3C", "#495F71"
    labels, rewards, colors = zip(*rows, strict=True)
    fig, axis = plt.subplots(figsize=(8.5, 4.55), facecolor="white")
    fig.subplots_adjust(left=0.30, right=0.94, top=0.80, bottom=0.29)
    fig.text(0.07, 0.93, "Blue Reward", fontsize=22, fontweight="bold", color=ink, va="top")

    axis.barh(range(len(rows)), rewards, left=0, height=0.49, color=colors, zorder=3)
    for index, value in enumerate(rewards):
        axis.annotate(
            score_label(value, 1),
            (value, index),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            weight="bold",
            color="white",
            fontsize=11,
        )

    axis.set(xlim=(200 * floor(min(rewards) / 200), 0), ylim=(2.50, -0.54))
    axis.axvline(0, linewidth=1.1, color="#7690A2", zorder=4, clip_on=False)
    axis.set_yticks(range(len(rows)), labels)
    axis.xaxis.set_major_locator(MultipleLocator(200))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: score_label(value)))
    axis.set_xlabel("Mean stock Blue reward per episode (higher is better)", color=ink, labelpad=10)
    axis.tick_params(axis="y", length=0, pad=10, colors=ink, labelsize=11)
    axis.tick_params(axis="x", length=0, pad=8, colors=muted, labelsize=10)
    axis.grid(axis="x", color="#DDE6EC", linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "left", "right"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color("#A8B8C4")
    fig.text(
        0.07,
        0.134,
        "Each checkpoint faced the same 320 cases across 20 held-out maps, four episode seeds, and four test Reds.",
        fontsize=9,
        color=muted,
    )
    fig.text(0.07, 0.093, "JAXborg averages four IPPO-LSTM checkpoints at 19.968M steps.", fontsize=9, color=muted)
    fig.text(0.07, 0.052, "Expert and Meta each use one released H-MARL checkpoint.", fontsize=9, color=muted)

    fig.savefig(RESULTS / "matched-blue-reward.png", dpi=190, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    plot(load_means())
