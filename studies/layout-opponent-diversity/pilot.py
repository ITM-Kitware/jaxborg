"""Prepare, evaluate and report the matched Blue training pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", prefix=f".{path.name}.", dir=path.parent, delete=False) as stream:
        os.fchmod(stream.fileno(), 0o640)
        pending = Path(stream.name)
    try:
        pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        os.link(pending, path)
    finally:
        pending.unlink()


def checkout(path):
    revision = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", path, "status", "--porcelain"], text=True)
    if status:
        raise ValueError(f"Run from a clean checkout: {path}")
    return revision


def read_plan(root):
    return json.loads((root / "inputs" / "manifest.json").read_text())


def verify_checkout(plan):
    revisions = {"study_revision": checkout(STUDY), "runtime_revision": checkout(Path.cwd())}
    for key, value in revisions.items():
        if plan[key] != value:
            raise ValueError(f"{key} differs from the prepared manifest")
    return revisions


def verify_topologies(root, plan, seeds):
    for seed in seeds:
        entry = plan["topologies"][str(seed)]
        if digest(root / entry["file"]) != entry["sha256"]:
            raise ValueError(f"Topology snapshot differs from the manifest: {seed}")


def prepare(root, stock_bank, extra_maps, learned_red):
    import yaml
    from jaxborg.evaluation.cia.fixed_topology import canonical_topology_fingerprint, validate_fixed_role_eligibility

    protocol = json.loads((HERE / "protocol.json").read_text())
    inputs = root / "inputs"
    inputs.mkdir(parents=True)
    plan = {
        **protocol,
        "study_revision": checkout(STUDY),
        "runtime_revision": checkout(Path.cwd()),
        "topologies": {},
    }
    training_maps = set(protocol["training_maps"]["stock"]) | {protocol["training_maps"]["replacement"]}
    evaluation_maps = set(protocol["evaluation"]["maps"])
    if training_maps & evaluation_maps:
        raise ValueError("Pilot evaluation maps must be outside training")
    fingerprints = set()
    for seed in sorted(training_maps | evaluation_maps):
        if seed in protocol["training_maps"]["stock"]:
            source = stock_bank / f"jax_seed_{seed:010d}.snapshot.npz"
        else:
            source = extra_maps / f"seed-{seed}.npz"
        validate_fixed_role_eligibility(source)
        fingerprint = canonical_topology_fingerprint(source)
        if fingerprint in fingerprints:
            raise ValueError(f"Duplicate topology: {source}")
        fingerprints.add(fingerprint)
        topology = inputs / "maps" / f"seed-{seed}.npz"
        topology.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, topology)
        plan["topologies"][str(seed)] = {"file": str(topology.relative_to(root)), "sha256": digest(topology)}
    red = inputs / "held-out" / learned_red.name
    red.parent.mkdir()
    shutil.copyfile(learned_red, red)
    sidecar = learned_red.with_name(f"recipe_{learned_red.stem}.yaml")
    if sidecar.is_file():
        shutil.copyfile(sidecar, red.with_name(sidecar.name))
    plan["evaluation"]["learned_red"] = {"file": str(red.relative_to(root)), "sha256": digest(red)}
    for trial in plan["trials"]:
        recipe = yaml.safe_load((HERE / "recipe.yaml").read_text())
        selected = sorted(training_maps) if trial["condition"] == "maps" else [0]
        recipe["train"]["topology_bank"] = [str(root / plan["topologies"][str(i)]["file"]) for i in selected]
        recipe["eval"]["topology_bank"] = [
            str(root / plan["topologies"][str(i)]["file"]) for i in protocol["evaluation"]["maps"]
        ]
        recipe_path = inputs / f"{trial['id']}.yaml"
        recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False))
        trial["recipe_sha256"] = digest(recipe_path)
        trial["maps"] = selected
    write_json(inputs / "manifest.json", plan)
    print(f"Prepared {len(plan['trials'])} training trials in {root}", flush=True)


def evaluate(root, task, update, smoke=False):
    from jaxborg.evaluation.jax_scripted_red import evaluate_jax_scripted_reds
    from jaxborg.evaluation.matchup_runner import evaluate_matchup

    from jaxborg.recipe import eval_variant
    from jaxborg.recipe import load as load_recipe

    plan = read_plan(root)
    verify_checkout(plan)
    trial = plan["trials"][task]["id"]
    stage = root / ("smoke" if smoke else "training") / trial / f"update-{update:04d}"
    completion = json.loads((stage / "complete.json").read_text())
    model = stage / "blue.safetensors"
    if digest(model) != completion["model_sha256"]:
        raise ValueError(f"Model hash differs from the completed checkpoint: {model}")
    recipe = load_recipe(str(stage / "recipe_blue.yaml"))
    panel = plan["evaluation"]
    verify_topologies(root, plan, panel["maps"])
    maps = [root / plan["topologies"][str(i)]["file"] for i in panel["maps"]]
    seeds = panel["seeds"]
    if smoke:
        maps, seeds = maps[:1], seeds[:1]
    variant = eval_variant(recipe)
    out = []
    for row in evaluate_jax_scripted_reds(
        model, base_variant=variant, topology_paths=maps, reds=panel["scripts"], seeds=seeds, recipe=recipe
    ):
        out.extend(
            {
                "opponent": row["eval_red"],
                "map": Path(path).stem,
                "seed": seed,
                "role": role,
                "reward": reward,
                "cia": cia,
            }
            for path, seed, role, reward, cia in zip(
                row["per_episode_topology_paths"],
                row["per_episode_seeds"],
                row["episode_role_map_ids"],
                row["per_episode"],
                row["per_episode_cia"],
                strict=True,
            )
        )
    red = root / panel["learned_red"]["file"]
    if digest(red) != panel["learned_red"]["sha256"]:
        raise ValueError(f"Held-out model hash differs from the manifest: {red}")
    result = evaluate_matchup(
        model,
        red,
        backend="jax",
        variant=variant,
        seeds=seeds,
        topology_path=maps,
        cia=recipe["eval"]["cia"],
        progress=False,
    )
    out.extend(
        {"opponent": "co-trained", "map": Path(path).stem, "seed": seed, "role": role, "reward": reward, "cia": cia}
        for path, seed, role, reward, cia in zip(
            result.episode_topology_paths,
            result.episode_seeds,
            result.episode_role_map_ids,
            result.blue_returns,
            result.per_episode_cia,
            strict=True,
        )
    )
    keys = {(row["opponent"], row["map"], row["seed"]) for row in out}
    expected = {(red, path.stem, seed) for red in (*panel["scripts"], "co-trained") for path in maps for seed in seeds}
    if keys != expected or len(out) != len(expected):
        raise ValueError(f"Incomplete evaluation for {trial}")
    destination = root / ("smoke-evaluation" if smoke else "evaluation") / f"update-{update:04d}" / f"{trial}.json"
    write_json(destination, {**completion, "episodes": out})
    print(f"{trial}: recorded {len(out)} matched test cases", flush=True)


def summarize(root, update):
    plan = read_plan(root)
    revisions = verify_checkout(plan)
    cases = {}
    matchups = {}
    evaluation = root / "evaluation" / f"update-{update:04d}"
    rows = []
    for trial in plan["trials"]:
        path = evaluation / f"{trial['id']}.json"
        record = json.loads(path.read_text())
        data = {(x["opponent"], x["map"], x["seed"], x["role"]): x for x in record["episodes"]}
        if not cases:
            cases = data
        if not data or data.keys() != cases.keys() or len(data) != len(record["episodes"]):
            raise ValueError(f"Evaluation cases differ for {trial['id']}")
        group = matchups.setdefault(trial["anchor"], {})
        group[trial["condition"]] = data
        for red in (*plan["evaluation"]["scripts"], "co-trained"):
            subset = [row for key, row in sorted(data.items()) if key[0] == red]
            rows.append(
                {
                    "trial": trial["id"],
                    "opponent": red,
                    "episodes": len(subset),
                    "stock_reward": mean(row["reward"] for row in subset),
                    **{key: mean(row["cia"][key] for row in subset) for key in ("c", "i", "a")},
                }
            )
    gains = {}
    for anchor, group in matchups.items():
        gains[anchor] = {}
        for panel in ("all", *plan["evaluation"]["scripts"], "co-trained"):
            keys = [key for key in sorted(cases) if panel == "all" or key[0] == panel]
            more_maps = mean(group["maps"][key]["reward"] - group["baseline"][key]["reward"] for key in keys)
            more_opponents = mean(group["opponents"][key]["reward"] - group["baseline"][key]["reward"] for key in keys)
            gains[anchor][panel] = {
                "more_maps": more_maps,
                "more_opponents": more_opponents,
                "maps_minus_opponents": more_maps - more_opponents,
            }
    output = root / "results" / f"update-{update:04d}.json"
    write_json(output, {**revisions, "paired_cases": len(cases), "returns": rows, "gains": gains})
    print(output)
    for anchor, panels in gains.items():
        print(anchor, panels["all"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_args = commands.add_parser("prepare")
    prepare_args.add_argument("root", type=Path)
    prepare_args.add_argument("stock_bank", type=Path)
    prepare_args.add_argument("extra_maps", type=Path)
    prepare_args.add_argument("learned_red", type=Path)
    eval_args = commands.add_parser("evaluate")
    eval_args.add_argument("root", type=Path)
    eval_args.add_argument("task", type=int)
    eval_args.add_argument("update", type=int)
    eval_args.add_argument("--smoke", action="store_true")
    report_args = commands.add_parser("summarize")
    report_args.add_argument("root", type=Path)
    report_args.add_argument("update", type=int)
    args = vars(parser.parse_args())
    command = args.pop("command")
    {"prepare": prepare, "evaluate": evaluate, "summarize": summarize}[command](**args)
