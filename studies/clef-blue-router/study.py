"""Compare visible Blue evidence forecasts from a shallow tree and CLEF Flash."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FEATURES = (
    "turn",
    "phase",
    "subnets",
    "suspicious_process_hosts",
    "suspicious_connection_hosts",
    "file_ioc_hosts",
    "decoy_ioc_hosts",
    "current_recovery_mode",
)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def cases_for_seed(source, seed, config, manifests):
    directory = source / str(seed)
    provenance = json.loads((directory / "summary.json").read_text())
    if (
        provenance["seed"] != seed
        or provenance["teacher_checkpoints"] != config["teacher_checkpoint_digest"]
        or provenance["cyborg_revision"] != config["expected_cyborg_revision"]
    ):
        raise ValueError(f"Wrong teacher trace identity for {seed}")
    horizon = config["future_steps"]
    for agent in range(5):
        name = f"blue_agent_{agent}_master.npz"
        path = directory / name
        digest = sha(path)
        if digest != provenance["trace_sha256"][name]:
            raise ValueError(f"Teacher trace checksum mismatch for {seed}/{name}")
        manifests[f"{seed}/{name}"] = digest
        with np.load(path, allow_pickle=False) as trace:
            obs, mode, episode, turn = (trace[name] for name in ("obs", "action", "episode", "turn"))
        subnets = 3 if agent == 4 else 1
        if obs.shape[1] != 1 + 75 * subnets:
            raise ValueError(f"Unexpected master observation width in {path}")
        for episode_id in np.unique(episode):
            in_episode = episode == episode_id
            idle = in_episode & ~np.all(obs == 1, axis=1)
            indices = np.flatnonzero(idle & (turn <= turn[in_episode].max() - horizon))
            recover = turn[idle & (mode == 1)]
            for i in indices:
                grouped = obs[i, 1:].reshape(subnets, 75)
                evidence = grouped[:, 59:]
                state = (
                    int(turn[i]),
                    int(obs[i, 0]),
                    subnets,
                    int(np.count_nonzero(grouped[:, 27:43])),
                    int(np.count_nonzero(grouped[:, 43:59])),
                    int(np.count_nonzero((evidence == 1) | (evidence == 2))),
                    int(np.count_nonzero(evidence == 3)),
                    int(mode[i]),
                )
                upcoming = (turn[i] < recover) & (recover <= turn[i] + horizon)
                yield {
                    "id": f"{seed}:{episode_id}:{agent}:{turn[i]}",
                    "values": dict(zip(FEATURES, state, strict=True)),
                    "target": int(np.any(upcoming)),
                }


def feature_matrix(rows):
    return np.asarray([[row["values"][name] for name in FEATURES] for row in rows], dtype=np.float32)


def prepare(args, config):
    from sklearn.tree import DecisionTreeClassifier, export_text

    manifests = {}
    training = [case for seed in config["fit_seeds"] for case in cases_for_seed(args.source, seed, config, manifests)]
    candidates = [
        case for seed in config["assessment_seeds"] for case in cases_for_seed(args.source, seed, config, manifests)
    ]
    rng = np.random.default_rng(config["assessment_selection_seed"])
    indices = sorted(rng.choice(len(candidates), config["assessment_cases"], replace=False))
    cases = [candidates[i] for i in indices]
    if len({row["id"] for row in cases}) != len(cases):
        raise ValueError("Selected duplicate assessment windows")
    tree = DecisionTreeClassifier(
        max_depth=config["max_depth"], min_samples_leaf=config["min_samples_leaf"], random_state=0
    )
    target = [row["target"] for row in training]
    tree.fit(feature_matrix(training), target)
    if tree.classes_.tolist() != [0, 1]:
        raise ValueError("The fit panel needs both routing outcomes")
    for row, probability in zip(cases, tree.predict_proba(feature_matrix(cases))[:, 1], strict=True):
        row["tree"] = float(probability)
        row["prior"] = statistics.mean(target)
        row["persist"] = row["values"]["current_recovery_mode"]
    args.output.mkdir()
    dump(args.output / "cases.json", cases)
    dump(args.output / "inputs.json", {"teacher_run": args.teacher_run, "trace_sha256": manifests})
    dump(
        args.output / "tree.json",
        {
            "training_windows": len(training),
            "depth": int(tree.get_depth()),
            "leaves": int(tree.get_n_leaves()),
            "rules": export_text(tree, feature_names=list(FEATURES)),
        },
    )


def state_text(values):
    fields = "\n".join(f"{name.replace('_', ' ')}: {values[name]}" for name in FEATURES)
    return (
        "CAGE 4 defender-visible observations from a single Blue agent. The native Expert "
        "chooses recovery when it has observed indicators of compromise. Inputs below are "
        "current observations and contain no future activity.\n" + fields
    )


def score(cases, responses):
    output = {}
    by_id = {row["id"]: row for row in responses}
    if len(cases) != len(responses) or set(by_id) != {row["id"] for row in cases}:
        raise ValueError("Assessment selection and CLEF replies differ")
    for arm in ("tree", "prior", "persist", "flash"):
        pairs = [(case["target"], by_id[case["id"]]["probability"] if arm == "flash" else case[arm]) for case in cases]
        if any(not math.isfinite(p) or not 0 <= p <= 1 for _, p in pairs):
            raise ValueError(f"Invalid probability in {arm}")
        output[arm] = {
            "brier": statistics.mean((y - p) ** 2 for y, p in pairs),
            "accuracy_at_half": statistics.mean(y == (p >= 0.5) for y, p in pairs),
        }
    return {
        "windows": len(cases),
        "positive_windows": sum(row["target"] for row in cases),
        "methods": output,
        "median_flash_seconds": statistics.median(row["seconds"] for row in responses),
    }


def infer(args, config):
    import torch

    if torch.cuda.device_count() != 1 or not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("CLEF Flash inference requires a single Slurm-allocated GPU")
    if sha(args.manifest) != args.manifest_sha256:
        raise ValueError("The Flash file manifest differs from the pinned release record")
    files = json.loads(args.manifest.read_text())
    for name, digest in files.items():
        if sha(args.model / name) != digest:
            raise ValueError(f"Flash file differs from release identity: {name}")
    sys.path.insert(0, str(args.model))
    from joint_schema_model import collate_records, encode_record, load_release_model

    cases = json.loads((args.source / "cases.json").read_text())
    questions = {
        "recovery": {
            "type": "noul",
            "instructions": (
                "Will this Blue defender enter recovery mode at least once in the next ten simulator transitions? "
                "Estimate from the current visible evidence and current mode."
            ),
        }
    }
    started = time.perf_counter()
    model, processor = load_release_model(args.model, device="cuda")
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    responses = []
    args.output.mkdir()
    for row in cases:
        started = time.perf_counter()
        record = {"state": state_text(row["values"]), "questions": questions}
        encoded = encode_record(processor.tokenizer, record, processor=processor, max_length=config["token_limit"])
        if len(encoded.input_ids) >= config["token_limit"]:
            raise ValueError(f"Would truncate assessment case {row['id']}")
        batch = collate_records([encoded], processor.tokenizer.pad_token_id, torch.device("cuda"))
        with torch.inference_mode():
            logits = model(batch)[0][0]
        torch.cuda.synchronize()
        probs = dict(zip(encoded.questions[0].option_ids, logits.float().softmax(-1).tolist(), strict=True))
        responses.append(
            {
                "id": row["id"],
                "probability": probs["true"],
                "tokens": len(encoded.input_ids),
                "seconds": time.perf_counter() - started,
            }
        )
    dump(args.output / "responses.json", responses)
    dump(args.output / "questions.json", questions)
    dump(
        args.output / "runtime.json",
        {
            "flash_revision": args.model_revision,
            "model_load_seconds": load_seconds,
            "files_sha256": files,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "input_cases_sha256": sha(args.source / "cases.json"),
        },
    )
    dump(args.output / "result.json", score(cases, responses))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    cpu = sub.add_parser("prepare")
    cpu.add_argument("--source", type=Path, required=True)
    cpu.add_argument("--teacher-run", required=True)
    cpu.add_argument("--output", type=Path, required=True)
    gpu = sub.add_parser("infer")
    for name in ("source", "output", "model", "manifest"):
        gpu.add_argument(f"--{name}", type=Path, required=True)
    gpu.add_argument("--manifest-sha256", required=True)
    gpu.add_argument("--model-revision", required=True)
    rebuild = sub.add_parser("rebuild")
    rebuild.add_argument("--cases", type=Path, required=True)
    rebuild.add_argument("--responses", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((HERE / "protocol.json").read_text())
    if args.phase == "prepare":
        prepare(args, config)
    elif args.phase == "infer":
        infer(args, config)
    else:
        print(json.dumps(score(json.loads(args.cases.read_text()), json.loads(args.responses.read_text())), indent=2))


if __name__ == "__main__":
    main()
