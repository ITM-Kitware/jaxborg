"""Rebuild the matched recovery and action-selection metrics from recorded traces."""

import json
import math
import statistics
from collections import Counter

import numpy as np
from jaxborg.blue_observation_contract import CAGE4_ENHANCED_OBS_SIZE
from study import DESIGN, digest, only, read

from jaxborg.actions.encoding import BLUE_REMOVE_END, BLUE_REMOVE_START, BLUE_RESTORE_END, BLUE_RESTORE_START


def trace_counts(path, mode):
    fields = read(path)["steps"]
    actions = np.asarray(fields["blue_actions"])
    busy = np.asarray(fields["blue_busy"], dtype=bool)
    effective = np.asarray(fields["blue_effective_action"])
    hosts = np.asarray(fields["blue_effective_host"])
    complete = np.asarray(fields["blue_effective_completes"], dtype=bool)
    before = np.asarray(fields["pre_host_compromised"])
    after = np.asarray(fields["post_host_compromised"])
    sessions_in = np.asarray(fields["pre_red_session_count"]).sum(axis=1)
    sessions_out = np.asarray(fields["post_red_session_count"]).sum(axis=1)
    masks = np.asarray(fields["blue_action_masks"], dtype=bool)
    observed = np.asarray(fields["blue_observations"], dtype=np.float32)[..., CAGE4_ENHANCED_OBS_SIZE:]
    if observed.shape != masks.shape or not np.take_along_axis(masks, actions[..., None], axis=-1).all():
        raise ValueError("Trace observation width or policy legality differs from the study contract")
    if observed[0].any():
        raise ValueError("Previous action must be empty at the start of each episode")
    if mode == "last":
        sums = observed[1:].sum(axis=-1)
        recovered_actions = observed[1:].argmax(axis=-1)
        if not np.all(sums == 1) or not np.array_equal(recovered_actions, actions[:-1]):
            raise ValueError("Feedback must report the previous sampled action on every tick")
    elif observed.any():
        raise ValueError("The control's feedback field must remain zero")

    remove = (effective >= BLUE_REMOVE_START) & (effective < BLUE_REMOVE_END)
    restore = (effective >= BLUE_RESTORE_START) & (effective < BLUE_RESTORE_END)
    idi = [np.flatnonzero(~busy[:, agent]) for agent in range(actions.shape[1])]
    counts = Counter(
        idle_choices=int((~busy).sum()),
        remove_starts=int(((actions >= BLUE_REMOVE_START) & (actions < BLUE_REMOVE_END) & ~busy).sum()),
        identical_choices=sum(
            int(np.sum(actions[ticks[1:], i] == actions[ticks[:-1], i])) for i, ticks in enumerate(idi)
        ),
    )
    for tick, agent in np.argwhere(complete & (remove | restore)):
        host = hosts[tick, agent]
        if not 0 <= host < before.shape[1]:
            continue
        if before[tick, host] <= 0 and sessions_in[tick, host] <= 0:
            continue
        counts["occupied_recovery_attempts"] += 1
        counts["useful_recovery"] += int(
            after[tick, host] < before[tick, host] or sessions_out[tick, host] < sessions_in[tick, host]
        )
        if (
            not remove[tick, agent]
            or after[tick, host] != before[tick, host]
            or sessions_out[tick, host] != sessions_in[tick, host]
        ):
            continue
        next_choice = idi[agent].searchsorted(tick, side="right")
        if next_choice == len(idi[agent]):
            continue
        counts["unchanged_remove_with_followup"] += 1
        follows = idi[agent][next_choice]
        if actions[follows, agent] == effective[tick, agent]:
            counts["immediate_repeated_remove"] += 1
    return dict(counts), float(sum(fields["blue_reward"]))


def metrics(root, receipt, mode):
    result = root / receipt["result"]
    if digest(result) != receipt["result_sha256"]:
        raise ValueError("Selected results hash changed")
    row = json.loads(only(result.read_text().splitlines()))
    panel = list(zip(row["per_episode_topology_fingerprints"], row["per_episode_seeds"], strict=True))
    expected = DESIGN["evaluation_layouts"] * len(DESIGN["evaluation_seeds"])
    if len(set(panel)) != expected or len(panel) != expected or len(receipt["traces"]) != expected:
        raise ValueError("Incomplete held-out panel")
    per_episode = []
    totals = Counter()
    paths = sorted(receipt["traces"], key=lambda name: int(name.rsplit("/", 1)[-1].split(".")[0]))
    for name, score, key in zip(paths, row["per_episode"], panel, strict=True):
        path = root / name
        if digest(path) != receipt["traces"][name]:
            raise ValueError("Selected trace hash changed")
        counts, observed_return = trace_counts(path, mode)
        if not math.isclose(observed_return, score, rel_tol=0, abs_tol=1e-5):
            raise ValueError("Summed trace reward differs from the recorded episode reward")
        totals.update(counts)
        per_episode.append({"case": key, "return": score, "counts": counts})
    retry_rate = 1000 * totals["immediate_repeated_remove"] / totals["idle_choices"]
    opportunities = totals["unchanged_remove_with_followup"]
    attempts = totals["occupied_recovery_attempts"]
    return panel, {
        "mean_return": statistics.mean(row["per_episode"]),
        "repeated_remove_per_1000_idle": retry_rate,
        "repeat_fraction_given_unchanged_remove": totals["immediate_repeated_remove"] / opportunities
        if opportunities
        else None,
        "useful_recovery_fraction": totals["useful_recovery"] / attempts if attempts else None,
        "totals": dict(totals),
        "episodes": per_episode,
    }


def analyze(root):
    panels, rows, missing, paired = [], {}, [], []
    for seed in DESIGN["training_seeds"]:
        for mode in DESIGN["observation_modes"]:
            trial = f"production-{mode}-{seed}"
            for decode in ("sample", "argmax"):
                file = root / "evaluations" / trial / f"{decode}.json"
                if not file.is_file():
                    missing.append({"trial": trial, "selection": decode})
                    continue
                receipt = read(file)
                panel, row = metrics(root, receipt, mode)
                if panels and panel != panels[0]:
                    raise ValueError("Policies or selection modes scored different cases")
                panels.append(panel)
                rows[f"{trial}/{decode}"] = {**row, "selection": receipt}
        for decode in ("sample", "argmax"):
            last = rows.get(f"production-last-{seed}/{decode}")
            zero = rows.get(f"production-zero-{seed}/{decode}")
            if last is not None and zero is not None:
                paired.append(
                    {
                        "seed": seed,
                        "selection": decode,
                        "return_last_minus_zero": last["mean_return"] - zero["mean_return"],
                        "repeats_per_1000_last_minus_zero": last["repeated_remove_per_1000_idle"]
                        - zero["repeated_remove_per_1000_idle"],
                    }
                )
    print(json.dumps({"cells": rows, "feedback_pairs": paired, "missing": missing}, indent=2, allow_nan=False))
