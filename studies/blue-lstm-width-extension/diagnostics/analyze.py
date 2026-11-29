"""Measure late PPO training and defensive behavior on frozen cases."""

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from jaxborg.actions.encoding import (
    BLUE_ANALYSE_END,
    BLUE_ANALYSE_START,
    BLUE_REMOVE_END,
    BLUE_REMOVE_START,
    BLUE_RESTORE_END,
    BLUE_RESTORE_START,
)

TRACKED = {
    "train_return": "train_episode_reward_mean",
    "entropy": "loss_entropy",
    "approx_kl": "ppo_kl_divergence",
    "clip_fraction": "ppo_clip_fraction",
    "value_explained_variance": "ppo_explained_variance",
    "value_loss": "loss_value",
}
COMPONENTS = ("reward_ria", "reward_lwf", "reward_asf", "action_cost")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def matched_cases(row):
    return list(zip(row["per_episode_topology_fingerprints"], row["per_episode_seeds"], strict=True))


def training_and_eval(plan, baseline, extension):
    rows = []
    logs, panels = {}, {}
    for seed in (42, 100, 314):
        for width in (256, 512):
            trial = f"production-{width}-{seed}"
            paths = (
                baseline / "ippo_jax" / trial / "metrics.jsonl",
                extension / "ippo_jax" / f"train-{trial}" / "metrics.jsonl",
            )
            metrics = []
            for path in paths:
                logs[str(path)] = digest(path)
                metrics.extend(json.loads(line) for line in path.read_text().splitlines())
            assert [x["cumulative_update_idx"] for x in metrics] == list(range(1, 2605))
            for row in metrics:
                assert row["lr"] == 0.0003
                assert row["backend.jax.parameters_finite"] == row["backend.jax.optimizer_state_finite"] == 1
            for steps in plan["checkpoints"]:
                checkpoint = steps // 48000
                window = metrics[checkpoint - plan["training_log_window_updates"] : checkpoint]
                phase = baseline if steps == plan["checkpoints"][0] else extension
                receipt = read(phase / "evaluations" / trial / f"{steps}.json")
                result = phase / receipt["result_path"]
                assert digest(result) == receipt["result_sha256"]
                score = read(result)
                keys = matched_cases(score)
                assert len(set(keys)) == len(score["per_episode"]) == 64
                if panels:
                    assert keys == next(iter(panels.values()))
                panels[trial, steps] = keys
                rows.append(
                    {
                        "width": width,
                        "seed": seed,
                        "steps": steps,
                        "heldout_return": statistics.mean(score["per_episode"]),
                        "heldout_by_layout": {
                            name: statistics.mean(
                                value
                                for (layout, _), value in zip(keys, score["per_episode"], strict=True)
                                if name == layout
                            )
                            for name in dict.fromkeys(layout for layout, _ in keys)
                        },
                        **{name: statistics.mean(row[key] for row in window) for name, key in TRACKED.items()},
                        "evaluation_result_sha256": receipt["result_sha256"],
                    }
                )
    return rows, logs


def trace_metrics(path):
    f = read(path)["steps"]
    selected = np.asarray(f["blue_actions"])
    busy = np.asarray(f["blue_busy"], dtype=bool)
    effective = np.asarray(f["blue_effective_action"])
    complete = np.asarray(f["blue_effective_completes"], dtype=bool)
    hosts = np.asarray(f["blue_effective_host"])
    before = np.asarray(f["pre_host_compromised"])
    after = np.asarray(f["post_host_compromised"])
    sessions_before = np.asarray(f["pre_red_session_count"]).sum(axis=1)
    sessions_after = np.asarray(f["post_red_session_count"]).sum(axis=1)
    idle_ticks = [np.flatnonzero(~busy[:, agent]) for agent in range(selected.shape[1])]
    assert len(selected) == len(f["blue_reward"]) == 500
    result = Counter(idle=int((~busy).sum()))
    for name, start, end in (
        ("analyse", BLUE_ANALYSE_START, BLUE_ANALYSE_END),
        ("remove", BLUE_REMOVE_START, BLUE_REMOVE_END),
        ("restore", BLUE_RESTORE_START, BLUE_RESTORE_END),
    ):
        result[f"starts_{name}"] = int(((selected >= start) & (selected < end) & ~busy).sum())
    result["immediate_exact_repeats"] = sum(
        int((selected[ticks[:-1], agent] == selected[ticks[1:], agent]).sum()) for agent, ticks in enumerate(idle_ticks)
    )
    result["compromised_host_ticks"] = int((before > 0).sum())

    remove = (effective >= BLUE_REMOVE_START) & (effective < BLUE_REMOVE_END)
    restore = (effective >= BLUE_RESTORE_START) & (effective < BLUE_RESTORE_END)
    for tick, agent in np.argwhere(complete & (remove | restore)):
        host = hosts[tick, agent]
        if not 0 <= host < before.shape[1]:
            continue
        action = "remove" if remove[tick, agent] else "restore"
        if before[tick, host] == 0 and sessions_before[tick, host] == 0:
            result[f"unoccupied_{action}"] += 1
            continue
        result[f"occupied_{action}"] += 1
        result[f"reduced_compromise_{action}"] += int(
            after[tick, host] < before[tick, host] or sessions_after[tick, host] < sessions_before[tick, host]
        )
        if action != "remove" or (after[tick, host], sessions_after[tick, host]) != (
            before[tick, host],
            sessions_before[tick, host],
        ):
            continue
        next_choice = idle_ticks[agent].searchsorted(tick, side="right")
        if next_choice == len(idle_ticks[agent]):
            continue
        result["unchanged_remove_with_followup"] += 1
        next_tick = idle_ticks[agent][next_choice]
        result["unchanged_remove_retry"] += int(selected[next_tick, agent] == effective[tick, agent])
    components = {key: sum(f[key]) for key in COMPONENTS}
    reward = sum(f["blue_reward"])
    assert math.isclose(reward, sum(components.values()), rel_tol=0, abs_tol=1e-5)
    return {"return": reward, "counts": dict(result), "components": components}


def replays(root, plan):
    rows, missing = [], []
    reference = None
    for cell in plan["replay_cells"]:
        path = root / "selections" / f"{cell['id']}.json"
        if not path.is_file():
            missing.append(cell["id"])
            continue
        selection = read(path)
        assert selection["scores_match"]
        measured = root / selection["evaluation"]
        assert digest(measured) == selection["evaluation_sha256"]
        score = read(measured)
        keys = matched_cases(score)
        assert len(set(keys)) == len(keys) == plan["heldout_layout_count"]
        if reference is None:
            reference = keys
        assert reference == keys
        episodes = []
        for key, expected, (name, hash_) in zip(keys, score["per_episode"], selection["traces"].items(), strict=True):
            trace = root / name
            assert digest(trace) == hash_
            row = trace_metrics(trace)
            assert math.isclose(row["return"], expected, rel_tol=0, abs_tol=1e-5)
            episodes.append({"case": key, **row})
        rows.append({"selection": selection, "episodes": episodes})
    return rows, missing


def summarize(rows):
    by_arm = defaultdict(list)
    for row in rows:
        selection = row["selection"]
        by_arm[selection["width"], selection["steps"]].extend(row["episodes"])
    summary = []
    for (width, steps), episodes in sorted(by_arm.items()):
        counts = Counter()
        for row in episodes:
            counts.update(row["counts"])
        summary.append(
            {
                "width": width,
                "steps": steps,
                "episodes": len(episodes),
                "return": statistics.mean(row["return"] for row in episodes),
                "components": {key: statistics.mean(row["components"][key] for row in episodes) for key in COMPONENTS},
                "mean_counts": {key: value / len(episodes) for key, value in counts.items()},
            }
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("extension", type=Path)
    args = parser.parse_args()
    plan = read(args.root / "source/plan.json")
    logs, log_hashes = training_and_eval(plan, args.baseline, args.extension)
    rows, missing = replays(args.root, plan)
    print(
        json.dumps(
            {
                "training_log_windows": logs,
                "training_log_sha256": log_hashes,
                "replay_selections": rows,
                "replay_summary": summarize(rows),
                "missing": missing,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
