"""Rebuild the archived CEC co-training reward comparisons."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

RESULTS = Path(__file__).resolve().parent / "results"
FAMILIES = ("IPPO", "MAPPO", "IPPO-LSTM")
CONDITIONS = ("1 map", "100 maps")
REFERENCES = ("H-MARL Expert", "H-MARL Meta")
LABELS = ("1 map", "100 maps", "H-MARL\nExpert", "H-MARL\nMeta")
COLORS = ("#356F9A", "#A9520B", "#487227", "#80518C")


def read_rows(filename):
    with (RESULTS / filename).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def panel(axis, title):
    axis.set_title(title, loc="left", weight="bold", fontsize=11)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.grid(axis="y", color="#E2E9EF", linewidth=0.75)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(axis="both", length=0, labelsize=9, pad=5, colors="#273F50")


def save(fig, filename, title, subtitle):
    fig.suptitle(title, x=0.07, y=0.98, ha="left", fontsize=18, weight="bold", color="#182C3C")
    fig.text(0.07, 0.875 if len(fig.axes) == 3 else 0.929, subtitle, fontsize=9, color="#273F50")
    fig.supylabel("Blue reward per episode", x=0.02, fontsize=10)
    fig.savefig(RESULTS / filename, dpi=175, facecolor="white")
    plt.close(fig)


def box(axis, position, values, color):
    axis.boxplot(
        values,
        positions=[position],
        widths=0.42,
        patch_artist=True,
        showfliers=False,
        boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.27},
        medianprops={"color": color, "linewidth": 1.4},
        whiskerprops={"color": color},
        capprops={"color": color},
    )
    axis.scatter(
        [position - 0.09, position, position + 0.09],
        values,
        s=23,
        color=color,
        zorder=4,
        edgecolors="white",
        linewidths=0.5,
    )


def scripted_plots(rows):
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.8))
    fig.subplots_adjust(left=0.078, right=0.987, top=0.76, bottom=0.23, wspace=0.29)
    trained_positions = (0, 0.65, 1.65, 2.30, 3.30, 3.95)
    reference_positions = (5.15, 6.45)
    for axis, red in zip(axes, ("Aggressive", "Stealthy", "Impact"), strict=True):
        panel(axis, red)
        selected = [r for r in rows if r["panel"] == "scripted" and r["test_red"] == red.lower()]
        for index, family in enumerate(FAMILIES):
            for offset, (blue, color) in enumerate(zip(CONDITIONS, COLORS[:2], strict=True)):
                values = [float(r["mean_return"]) for r in selected if r["family"] == family and r["blue"] == blue]
                box(axis, trained_positions[2 * index + offset], values, color)
            midpoint = mean(trained_positions[2 * index : 2 * index + 2])
            axis.text(
                midpoint,
                -0.155,
                family,
                transform=axis.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=8,
                weight="bold",
            )
        for position, blue, color in zip(reference_positions, REFERENCES, COLORS[2:], strict=True):
            (row,) = [r for r in selected if r["family"] == "MAPPO" and r["blue"] == blue]
            value = float(row["mean_return"])
            axis.errorbar(position, value, yerr=float(row["episode_sd"]), capsize=4, fmt="D", markersize=4, color=color)
        axis.set_xticks((*trained_positions, *reference_positions), ("1", "100") * 3 + LABELS[2:], fontsize=7.5)
        axis.set_xlim(-0.52, 7)
    save(
        fig,
        "cotraining-scripted-reds.png",
        "Blue reward against scripted Reds",
        "Co-trained Blue groups show 1 or 100 training maps. H-MARL points show mean ± episode SD.",
    )


def learned_plots(rows):
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.3))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.81, bottom=0.085, hspace=0.70, wspace=0.32)
    for index, condition in enumerate(CONDITIONS):
        fig.text(0.07, (0.872, 0.452)[index], f"Reds trained on {condition}", fontsize=11, weight="bold")
        for axis, family in zip(axes[index], FAMILIES, strict=True):
            panel(axis, f"{family} Red pool")
            selected = [
                r for r in rows if r["family"] == family and r["panel"] == f"learned Red trained on {condition}"
            ]
            for position, (blue, color) in enumerate(zip((*CONDITIONS, *REFERENCES), COLORS, strict=True)):
                by_seed = defaultdict(list)
                for row in selected:
                    if row["blue"] == blue:
                        by_seed[row["training_seed"] or row["test_red"]].append(float(row["mean_return"]))
                box(axis, position, [mean(scores) for _, scores in sorted(by_seed.items())], color)
            axis.set_xticks(range(4), LABELS)
            axis.set_xlim(-0.55, 3.55)
    save(
        fig,
        "cotraining-learned-reds.png",
        "Blue reward against learned Reds",
        "Co-trained Blue points are training-seed averages. H-MARL points are one per Red seed.",
    )


def stock_fsm_curves(rows, checkpoints):
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.8))
    fig.subplots_adjust(left=0.078, right=0.91, top=0.77, bottom=0.18, wspace=0.76)
    for axis, family in zip(axes, FAMILIES, strict=True):
        panel(axis, family)
        endpoints = []
        for blue, color in zip(CONDITIONS, COLORS[:2], strict=True):
            by_step = defaultdict(list)
            for row in checkpoints:
                if row["family"] == family and row["blue"] == blue:
                    by_step[int(row["training_steps"])].append(float(row["mean_return"]))
            steps = sorted(by_step)
            grid = [step / 1_000_000 for step in steps]
            centers = [mean(by_step[step]) for step in steps]
            spreads = [stdev(by_step[step]) for step in steps]
            axis.plot(grid, centers, color=color, linewidth=1.3)
            axis.fill_between(
                grid,
                [c - s for c, s in zip(centers, spreads, strict=True)],
                [c + s for c, s in zip(centers, spreads, strict=True)],
                color=color,
                alpha=0.17,
            )
            endpoints.append((centers[-1], blue, color))
        for blue, color in zip(REFERENCES, COLORS[2:], strict=True):
            (row,) = [
                r
                for r in rows
                if r["family"] == family and r["test_red"] == "fsm" and r["blue"] == blue and r["panel"] == "scripted"
            ]
            value = float(row["mean_return"])
            axis.axhline(value, color=color, linewidth=1.1, linestyle="--")
        span = axis.get_ylim()[1] - axis.get_ylim()[0]
        offsets = (-5, 5) if abs(endpoints[0][0] - endpoints[1][0]) < 0.06 * span else (0, 0)
        for offset, (value, label, color) in zip(offsets, sorted(endpoints), strict=True):
            axis.annotate(
                label, (50, value), xytext=(5, offset), textcoords="offset points", color=color, va="center", fontsize=8
            )
        for offset, (blue, color) in zip((6, -6), zip(REFERENCES, COLORS[2:], strict=True), strict=True):
            (value,) = [
                float(r["mean_return"])
                for r in rows
                if r["family"] == family and r["test_red"] == "fsm" and r["blue"] == blue and r["panel"] == "scripted"
            ]
            axis.annotate(
                blue, (50, value), xytext=(5, offset), textcoords="offset points", color=color, va="center", fontsize=8
            )
        axis.set_xlim(4.8, 50)
        axis.set_xticks([10, 20, 30, 40, 50])
    fig.supxlabel("Training environment steps (millions)", y=0.025, fontsize=10)
    save(
        fig,
        "cotraining-stock-fsm.png",
        "Blue reward against stock FSM during training",
        "Solid lines show mean ± SD across training seeds. Dashed lines show the frozen H-MARL references.",
    )


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    matchups = read_rows("cotraining-matched-rewards.csv")
    stock_fsm_curves(matchups, read_rows("cotraining-stock-fsm.csv"))
    scripted_plots(matchups)
    learned_plots(matchups)
