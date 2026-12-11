"""Rebuild the study figures from the published 20M Blue reward averages."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
SETUPS = (
    ("baseline", "1 map, 1 Red", "#647184", "o"),
    ("opponents", "1 map, 4 Reds", "#007A82", "s"),
    ("maps", "100 maps, 1 Red", "#B85215", "D"),
)
MAIN_SETS = (("aggressive", 42), ("aggressive", 314), ("cia_i", 100), ("cia_i", 271))
LEARNED_SETS = (("aggressive", 42), ("cia_i", 100))
MAIN_REDS = ("fsm", "impact", "cia_a", "co-trained-100-map-200")
LEARNED_REDS = (
    ("co-trained-1-map-42", "1 map\nseed 42"),
    ("co-trained-1-map-100", "1 map\nseed 100"),
    ("co-trained-1-map-200", "1 map\nseed 200"),
    ("co-trained-100-map-200", "100 maps\nseed 200"),
)


def read_rewards():
    records = {}
    with (HERE / "blue-reward-20m.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (
                row["test_panel"],
                row["single_training_red"],
                int(row["blue_training_seed"]),
                row["training_setup"],
                row["test_red"],
            )
            if key in records or int(row["episodes"]) != 80 or int(row["training_steps"]) != 19_968_000:
                raise ValueError(f"Unexpected evaluation record {key}")
            records[key] = float(row["mean_stock_blue_reward"])
    return records


def format_score(value, places=1):
    return f"{value:,.{places}f}".replace("-", "\N{MINUS SIGN}")


def plot_final_rewards(rewards):
    figure, axis = plt.subplots(figsize=(9.2, 4.55))
    figure.subplots_adjust(left=0.24, right=0.97, bottom=0.17, top=0.79)
    figure.suptitle("Blue reward by training arm at 20M steps", x=0.24, y=0.95, ha="left", fontweight="bold")
    figure.text(0.24, 0.86, "Large markers show arm averages. Labeled dots show training seeds.", ha="left")

    for row, (setup, _, color, marker) in enumerate(SETUPS):
        scores = [
            mean(rewards["main_20_maps", anchor, seed, setup, red] for red in MAIN_REDS) for anchor, seed in MAIN_SETS
        ]
        center = mean(scores)
        center_y = row - 0.30
        axis.scatter(center, center_y, color=color, marker=marker, s=65, zorder=3)
        axis.annotate(
            format_score(center),
            (center, center_y),
            xytext=(9, 0),
            textcoords="offset points",
            va="center",
            color=color,
            fontweight="bold",
        )

        # Keep the seed labels in the same order within every arm.
        for (_, seed), score, offset in zip(MAIN_SETS, scores, (-0.06, 0.10, 0.26, 0.42), strict=True):
            seed_y = row + offset
            axis.scatter(score, seed_y, facecolors="white", edgecolors=color, s=28, linewidths=1.2, zorder=3)
            axis.annotate(
                str(seed),
                (score, seed_y),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                color="#36455A",
                fontsize=8.5,
            )

    for row in range(len(SETUPS) - 1):
        axis.axhline(row + 0.55, color="#C6D0DC", linewidth=0.8)
    axis.set_xlim(-1260, -1035)
    axis.set_ylim(2.55, -0.45)
    axis.set_yticks(range(len(SETUPS)), [label for _, label, _, _ in SETUPS])
    axis.tick_params(axis="y", length=0, pad=9)
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: format_score(value, 0)))
    axis.grid(axis="x", color="#DDE4EC", zorder=1)
    axis.set_xlabel("Mean stock Blue reward (higher is better)", labelpad=8)
    figure.savefig(HERE / "final-blue-reward.png", dpi=165)
    plt.close(figure)


def plot_learned_reds(rewards):
    figure, axis = plt.subplots(figsize=(9.2, 4.75))
    figure.subplots_adjust(left=0.17, right=0.975, bottom=0.16, top=0.75)
    figure.suptitle("Blue reward by training arm against learned Reds", x=0.17, y=0.96, ha="left", fontweight="bold")
    figure.legend(
        handles=[Patch(facecolor=color, label=label) for _, label, color, _ in SETUPS],
        loc="upper left",
        bbox_to_anchor=(0.165, 0.91),
        ncol=3,
        frameon=False,
    )
    for (setup, _, color, _), offset in zip(SETUPS, (-0.24, 0, 0.24), strict=True):
        scores = []
        for red, _ in LEARNED_REDS:
            panel = "main_20_maps" if red == MAIN_REDS[-1] else "additional_learned_reds"
            scores.append(mean(rewards[panel, anchor, seed, setup, red] for anchor, seed in LEARNED_SETS))
        positions = [i + offset for i in range(len(scores))]
        axis.barh(positions, scores, height=0.20, color=color, zorder=3)
        for position, score in zip(positions, scores, strict=True):
            axis.annotate(
                format_score(score),
                (score, position),
                xytext=(-4, 0),
                textcoords="offset points",
                va="center",
                ha="right",
                fontsize=8.5,
                color=color,
            )
    axis.set_xlim(-3480, 0)
    axis.set_ylim(3.55, -0.55)
    axis.set_xticks((-3000, -2000, -1000, 0))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: format_score(value, 0)))
    axis.grid(axis="x", color="#DDE4EC", zorder=1)
    axis.tick_params(axis="y", length=0, pad=9)
    axis.set_yticks(range(len(LEARNED_REDS)), [label for _, label in LEARNED_REDS])
    axis.set_xlabel("Mean stock Blue reward (higher is better)", labelpad=8)
    figure.savefig(HERE / "blue-reward-by-learned-red.png", dpi=165)
    plt.close(figure)


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": "#1B2A3D",
            "axes.labelcolor": "#1B2A3D",
            "axes.edgecolor": "#A3B0BF",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "xtick.color": "#36455A",
            "ytick.color": "#36455A",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    data = read_rewards()
    plot_final_rewards(data)
    plot_learned_reds(data)
