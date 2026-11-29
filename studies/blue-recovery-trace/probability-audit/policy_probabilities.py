"""Audit defensive probabilities on a frozen recorded recovery trajectory."""

import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxborg.evaluation.matchup_runner import load_matchup_policy

from jaxborg.actions.encoding import BLUE_ANALYSE_START, BLUE_REMOVE_END, BLUE_REMOVE_START, BLUE_RESTORE_START
from jaxborg.evaluation.capture_store import load_records
from jaxborg.policies import initial_carry, policy_step

root, prior, dest = map(Path, sys.argv[1:])
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
verification = json.loads((root / "verification.json").read_text())
if not verification["expected_and_actual_identical"]:
    raise ValueError("Require an exact replay of all selected episode scores")
assert jax.default_backend() == "cpu"
trial = "production-512-42"
receipt = json.loads((prior / "evaluations" / trial / "49968000.json").read_text())
store = prior / "evidence" / trial
checkpoint = next(x for x in load_records(store) if x["id"] == receipt["checkpoint"])
model = store / checkpoint["uri"]
assert checkpoint["sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
policy = load_matchup_policy(model, team="blue", backend="jax")


@jax.jit
def action_probabilities(observations, masks, weights):
    def forward(carry, inputs):
        obs, available = inputs
        distribution, _, carry = policy_step(policy.module, weights, obs, available, carry=carry)
        return carry, jax.nn.softmax(distribution.logits, axis=-1)

    carry = initial_carry(policy.module, observations.shape[1])
    return jax.lax.scan(forward, carry, (observations, masks))[1]


def inspect(path):
    data = json.loads(path.read_text())["steps"]
    obs = np.asarray(data["blue_observations"], dtype=np.float32)
    masks = np.asarray(data["blue_action_masks"], dtype=np.bool_)
    actions = np.asarray(data["blue_actions"])
    busy = np.asarray(data["blue_busy"], dtype=np.bool_)
    hosts = np.asarray(data["blue_submitted_host"])
    effective = np.asarray(data["blue_effective_action"])
    completes = np.asarray(data["blue_effective_completes"], dtype=np.bool_)
    compromised_before = np.asarray(data["pre_host_compromised"])
    compromised_after = np.asarray(data["post_host_compromised"])
    sessions_before = np.asarray(data["pre_red_session_count"]).sum(axis=1)
    sessions_after = np.asarray(data["post_red_session_count"]).sum(axis=1)
    assert obs.shape == (500, 5, 450) and obs.shape[:2] == actions.shape == busy.shape
    assert np.take_along_axis(masks, actions[..., None], axis=-1).all()
    probabilities = np.asarray(action_probabilities(jnp.asarray(obs), jnp.asarray(masks), policy.weights))
    assert np.isfinite(probabilities).all()
    removes = (actions >= BLUE_REMOVE_START) & (actions < BLUE_REMOVE_END) & ~busy
    choices, repeats = [], []
    for tick, agent in np.argwhere(removes):
        action, host = actions[tick, agent], hosts[tick, agent]
        slot = action - BLUE_REMOVE_START
        if host < 0 or host >= compromised_before.shape[1]:
            continue
        finish = next(
            (
                t
                for t in range(tick, min(tick + 5, len(actions)))
                if effective[t, agent] == action and completes[t, agent]
            ),
            None,
        )
        if finish is None:
            continue
        no_net_reduction = (
            compromised_after[finish, host] >= compromised_before[finish, host]
            and sessions_after[finish, host] >= sessions_before[finish, host]
        )
        still_compromised = bool(compromised_after[finish, host] > 0 or sessions_after[finish, host] > 0)
        row = {
            "tick": int(tick),
            "agent": int(agent),
            "target": int(host),
            "no_net_reduction": bool(no_net_reduction),
            "still_compromised": still_compromised,
        }
        choices.append(row)
        next_idle = next((t for t in range(finish + 1, len(actions)) if not busy[t, agent]), None)
        if no_net_reduction and next_idle is not None and actions[next_idle, agent] == action:
            p = probabilities[next_idle, agent]
            repeats.append(
                {
                    **row,
                    "repeat_at": next_idle,
                    "repeat_probability": float(p[action]),
                    "top_1": bool(np.argmax(p) == action),
                    "analyse_same_host": float(p[BLUE_ANALYSE_START + slot]),
                    "restore_same_host": float(p[BLUE_RESTORE_START + slot]),
                    "visible_file_or_ioc": bool(obs[next_idle, agent, 210:].reshape(5, 48)[[1, 4], slot].any()),
                    "visible_process_or_network_history": bool(
                        obs[next_idle, agent, 210:].reshape(5, 48)[[2, 3], slot].any()
                    ),
                }
            )
    return {"file": str(path), "choices": choices, "repeat_after_no_net_reduction": repeats}


attempt = Path(verification["attempt"])
files = sorted((attempt / "artifacts" / "trajectories").glob("*.json"))
if len(files) != 4:
    raise ValueError("Expected exactly four verified trajectories")
rows = [inspect(path) for path in files]
all_repeats = [repeat for row in rows for repeat in row["repeat_after_no_net_reduction"]]
summary = {
    "checkpoint_sha256": checkpoint["sha256"],
    "episodes": rows,
    "repeats": len(all_repeats),
    "top_1_repeats": sum(r["top_1"] for r in all_repeats),
    "still_compromised_repeats": sum(r["still_compromised"] for r in all_repeats),
    "median_repeat_probability": statistics.median(r["repeat_probability"] for r in all_repeats)
    if all_repeats
    else None,
}
with dest.open("x") as f:
    json.dump(summary, f, indent=2, allow_nan=False)
    f.write("\n")
print({key: value for key, value in summary.items() if key != "episodes"})
