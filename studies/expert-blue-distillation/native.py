"""Record or evaluate Blue subpolicy decisions in the released native evaluator."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def contract():
    return json.loads((HERE / "protocol.json").read_text())


def pinned_checkout(path, revision):
    git = ["git", "-C", str(path)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != revision:
        raise ValueError(f"Wrong source revision at {path}")
    if subprocess.check_output([*git, "status", "--porcelain"], text=True):
        raise ValueError(f"Source checkout differs from its declared revision: {path}")


def checkpoint_digest(path):
    files = [*path.glob("policies/*/policy_state.pkl"), path / "algorithm_state.pkl"]
    if len(files) != 16:
        raise ValueError("Expected the 16 released H-MARL checkpoint files")
    hashes = sorted(hashlib.md5(file.read_bytes(), usedforsecurity=False).hexdigest() for file in files)
    return hashlib.md5(("\n".join(hashes) + "\n").encode(), usedforsecurity=False).hexdigest()


def actor(inputs, outputs, hidden):
    return torch.nn.Sequential(torch.nn.Linear(inputs, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, outputs))


def read_actors(path, width):
    with np.load(path, allow_pickle=False) as archive:
        weights = {key: torch.from_numpy(archive[key]) for key in archive.files}
    result = {}
    for name in {key.split(".", 1)[0] for key in weights}:
        tensors = {key.split(".", 1)[1]: value for key, value in weights.items() if key.startswith(f"{name}.")}
        module = actor(tensors["0.weight"].shape[1], tensors["2.weight"].shape[0], width)
        module.load_state_dict(tensors)
        result[name] = module.eval()
    return result


class DecisionLog:
    def __init__(self):
        self.rows = defaultdict(list)
        self.episode = -1
        self.turn = 0
        self.layouts = []

    def wrap(self, env, original, reset_seeds=None):
        wrapped = original(env)
        reset = wrapped.reset
        step = wrapped.step

        def record_reset(*args, **kwargs):
            self.episode += 1
            self.turn = 0
            if reset_seeds is not None:
                kwargs["seed"] = reset_seeds[self.episode]
            result = reset(*args, **kwargs)
            if reset_seeds is not None:
                state = env.environment_controller.state
                hosts = sorted(
                    (host, str(address), sorted(map(str, state.hosts[host].services)))
                    for host, address in state.hostname_ip_map.items()
                )
                self.layouts.append(hashlib.sha256(json.dumps(hosts).encode()).hexdigest())
            return result

        def record_step(*args, **kwargs):
            result = step(*args, **kwargs)
            if result[0] and next(iter(result[0])).endswith("_master"):
                self.turn += 1
            return result

        wrapped.reset = record_reset
        wrapped.step = record_step
        return wrapped

    def record(self, name, native_agent, obs, action_space):
        del action_space
        action, _, extras = native_agent.policy.compute_single_action(obs=obs)
        mask = np.asarray(obs["action_mask"], dtype=np.bool_)
        inputs = np.asarray(obs["observations"], dtype=np.float32)
        raw = np.asarray(extras["action_dist_inputs"], dtype=np.float32)
        if inputs.ndim != 1 or raw.shape != mask.shape or not mask[int(action)]:
            raise ValueError(f"Unexpected native Blue distribution for {name}")
        score = raw[mask].astype(np.float64)
        prob = np.zeros(raw.shape, dtype=np.float32)
        prob[mask] = np.exp(score - score.max()) / np.exp(score - score.max()).sum()
        self.rows[name].append((inputs.copy(), mask.copy(), prob, int(action), self.episode, self.turn))
        return action

    def save(self, directory):
        fields = ("obs", "mask", "prob", "action", "episode", "turn")
        checksums = {}
        for name, rows in sorted(self.rows.items()):
            arrays = {field: np.stack(column) for field, column in zip(fields, zip(*rows), strict=True)}
            path = directory / f"{name}.npz"
            np.savez_compressed(path, **arrays)
            checksums[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return checksums


@torch.no_grad()
def student_action(module, obs, action_space):
    del action_space
    mask = torch.as_tensor(obs["action_mask"], dtype=torch.bool)
    if mask.sum() == 1:
        return int(mask.nonzero().item())
    logits = module(torch.as_tensor(obs["observations"], dtype=torch.float32))
    return int(torch.multinomial(logits.masked_fill(~mask, -torch.inf).softmax(-1), 1).item())


def run(args):
    cfg = contract()
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Set PYTHONHASHSEED=0 before starting Python")
    pinned_checkout(args.runtime / "cyborg", cfg["native_cyborg"])
    pinned_checkout(args.runtime / "hmarl", cfg["teacher_source"])
    hmarl = args.runtime / "hmarl/h-marl-3policy"
    checkpoint = hmarl / "saved_policies/sub/iter_49"
    if checkpoint_digest(checkpoint) != cfg["checkpoint_digest"]:
        raise ValueError("The released teacher checkpoint digest differs")
    args.output.mkdir(parents=True)
    sys.path[:0] = [str(args.runtime / "cyborg"), str(hmarl / "subpolicies")]
    os.chdir(hmarl)
    import evaluation

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    original = evaluation.load_submission(str(hmarl / "subpolicies"))
    traces = DecisionLog()
    agents = dict(original.AGENTS)
    reset_seeds = None
    if args.stage == "evaluate":
        reset_seeds = [
            args.seed + index * cfg["evaluation_reset_stride"] for index in range(cfg["episodes_per_stream"])
        ]

    def wrap(env):
        return traces.wrap(env, original.wrap, reset_seeds)

    if args.stage == "collect":
        agents = {name: recorder(traces, name, agent) for name, agent in agents.items()}
    if args.model:
        frozen = read_actors(args.model, cfg["hidden_width"])
        expected = {name for name in agents if not name.endswith("_master")}
        if set(frozen) != expected:
            raise ValueError("The student must supply every Blue subpolicy")
        agents.update({name: SimpleNamespace(get_action=bind_student(module)) for name, module in frozen.items()})
    submission = SimpleNamespace(NAME=original.NAME, TEAM=original.TEAM, TECHNIQUE=args.label, AGENTS=agents, wrap=wrap)
    rewards = []

    def record_returns(values):
        rewards.extend(map(float, values))
        return statistics.stdev(values)

    evaluation.stdev = record_returns
    evaluation.run_evaluation(
        submission, str(args.output), max_eps=cfg["episodes_per_stream"], write_to_file=False, seed=args.seed
    )
    if len(rewards) != cfg["episodes_per_stream"] or not np.isfinite(rewards).all():
        raise ValueError("Native evaluator did not return the full cohort")
    files = traces.save(args.output)
    result = {
        "stage": args.stage,
        "label": args.label,
        "seed": args.seed,
        "returns": rewards,
        "mean": statistics.mean(rewards),
        "teacher_checkpoints": cfg["checkpoint_digest"],
        "teacher_revision": cfg["teacher_source"],
        "cyborg_revision": cfg["native_cyborg"],
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest() if args.model else None,
        "trace_sha256": files,
        "layout_seeds": reset_seeds,
        "initial_layout_fingerprints": traces.layouts,
    }
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


def recorder(traces, name, agent):
    def get_action(obs, action_space):
        return traces.record(name, agent, obs, action_space)

    return SimpleNamespace(get_action=get_action)


def bind_student(module):
    def get_action(obs, action_space):
        return student_action(module, obs, action_space)

    return get_action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "evaluate"))
    parser.add_argument("--runtime", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--model", type=lambda value: Path(value).resolve())
    parser.add_argument("--label", default="released")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
