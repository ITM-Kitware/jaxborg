"""Rebuild the study figures from the published 20M Blue reward averages."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
SETUPS = (
    ("baseline", "1 map, 1 Red", "#647184", "o"),
    ("opponents", "1 map, 4 Reds", "#007A82", "s"),
    ("maps", "100 maps, 1 Red", "#B85215", "D"),
)
SETS = (
    ("aggressive", 42, "Aggressive, seed 42"),
    ("aggressive", 314, "Aggressive, seed 314"),
    ("cia_i", 100, "CIA-I, seed 100"),
    ("cia_i", 271, "CIA-I, seed 271"),
)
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
    figure, axis = plt.subplots(figsize=(9.6, 4.65))
    figure.subplots_adjust(left=0.24, right=0.975, bottom=0.16, top=0.77)
    figure.suptitle("Blue reward at 20M steps on 20 held-out maps", x=0.24, y=0.96, ha="left", fontweight="bold")
    handles = [
        Line2D([], [], color=color, marker=marker, linestyle="none", label=label, markersize=7)
        for _, label, color, marker in SETUPS
    ]
    figure.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.23, 0.90), ncol=3, frameon=False, handletextpad=0.35
    )
    for row, (anchor, seed, _) in enumerate(SETS):
        if row % 2 == 0:
            axis.axhspan(row - 0.5, row + 0.5, color="#F2F5F8", zorder=0)
        for (setup, _, color, marker), offset in zip(SETUPS, (-0.20, 0, 0.20), strict=True):
            value = mean(rewards["main_20_maps", anchor, seed, setup, red] for red in MAIN_REDS)
            y = row + offset
            axis.scatter(value, y, color=color, marker=marker, s=45, zorder=3)
            axis.annotate(
                format_score(value), (value, y), xytext=(7, 0), textcoords="offset points", va="center", color=color
            )
    axis.set_xlim(-1260, -1010)
    axis.set_ylim(3.5, -0.5)
    axis.set_yticks(range(len(SETS)), [label for _, _, label in SETS])
    axis.tick_params(axis="y", length=0, pad=9)
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: format_score(value, 0)))
    axis.grid(axis="x", color="#DDE4EC", zorder=1)
    axis.set_xlabel("Mean stock Blue reward (higher is better)", labelpad=8)
    figure.savefig(HERE / "final-blue-reward.png", dpi=165)
    plt.close(figure)


def plot_learned_reds(rewards):
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(11.7, 5.55))
    figure.subplots_adjust(left=0.15, right=0.981, bottom=0.15, top=0.77, wspace=0.14)
    figure.suptitle("Blue reward at 20M steps against learned Reds", x=0.15, y=0.96, ha="left", fontweight="bold")
    figure.legend(
        handles=[Patch(facecolor=color, label=label) for _, label, color, _ in SETUPS],
        loc="upper left",
        bbox_to_anchor=(0.145, 0.91),
        ncol=3,
        frameon=False,
    )
    for axis, (anchor, seed, title) in zip(axes, (SETS[0], SETS[2]), strict=True):
        for (setup, _, color, _), offset in zip(SETUPS, (-0.24, 0, 0.24), strict=True):
            scores = [
                rewards["main_20_maps" if red == MAIN_REDS[-1] else "additional_learned_reds", anchor, seed, setup, red]
                for red, _ in LEARNED_REDS
            ]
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
        axis.set_title(title, loc="left", fontweight="bold", pad=8)
        axis.set_xlim(-3700, 0)
        axis.set_ylim(3.55, -0.55)
        axis.set_xticks((-3000, -2000, -1000, 0))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: format_score(value, 0)))
        axis.grid(axis="x", color="#DDE4EC", zorder=1)
        axis.tick_params(axis="y", length=0, pad=9)
    axes[0].set_yticks(range(len(LEARNED_REDS)), [label for _, label in LEARNED_REDS])
    figure.supxlabel("Mean stock Blue reward (higher is better)", y=0.04)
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
