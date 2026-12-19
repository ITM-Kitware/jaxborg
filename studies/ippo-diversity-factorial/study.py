"""Build the IPPO comparison and control its serial chain of Slurm arrays."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from itertools import product
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE = REPO / "recipes/cotraining/alignment/unaligned/cotraining_ippo_unaligned.yaml"
SEEDS = (42, 100, 200)
WINDOW = 70
PILOT = 418
FINAL = 1458


def boundaries(start, finish):
    return [*range(start + WINDOW, finish, WINDOW), finish]


def previous(stop):
    sequence = [0, *boundaries(0, PILOT), *boundaries(PILOT, FINAL)]
    if stop not in sequence[1:]:
        raise ValueError(stop)
    return sequence[sequence.index(stop) - 1]


def run(*args):
    return subprocess.check_output(args, cwd=REPO, text=True).strip()


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def sidecar(model):
    return model.with_name(f"recipe_{model.stem.removeprefix('model_')}.yaml")


def recipe(maps, pool):
    data = yaml.safe_load(SOURCE.read_text())
    data["meta"] = {"name": f"ippo_maps{maps}_frozen{len(pool)}"}
    data["train"]["topology_generation"]["count"] = maps
    data["train"]["frozen_red_pool"] = pool
    data["jax"]["checkpoint_every_updates"] = 209
    data["mlflow"]["checkpoint_eval"]["every_steps"] = 0
    data["eval"] = {k: data["eval"][k] for k in ("variant", "cia", "topology_generation", "topology_sampling")}
    return data


def build(root, *, write=False):
    bank = json.loads((root / "bank.json").read_text())
    reds = bank["frozen"]
    if [x["seed"] for x in reds] != list(SEEDS) or len({x["sha256"] for x in reds}) != 3:
        raise ValueError("Three distinct frozen Reds are required")
    if {(x["maps"], x["seed"]) for x in bank["controls"]} != set(product((1, 100), SEEDS)):
        raise ValueError("Missing historical controls")
    tasks = []
    for seed, maps, size in product(SEEDS, (1, 100), (1, 3)):
        # Rotate the single opponent across blocks and avoid using the Blue seed.
        opponent = reds[(SEEDS.index(seed) + 1) % len(reds)]
        pool = [opponent] if size == 1 else reds
        spec = recipe(maps, pool)
        name = spec["meta"]["name"] + f"_seed{seed}"
        path = root / "recipes" / f"{name}.yaml"
        resolved = yaml.safe_dump(spec, sort_keys=False)
        if write:
            path.write_text(resolved)
        elif path.read_text() != resolved:
            raise ValueError(path)
        tasks.append(
            dict(
                seed=seed,
                maps=maps,
                pool=size,
                red_seeds=[r["seed"] for r in pool],
                recipe=path.name,
                sha256=sha(path),
                tag=f"{root.name}_{name}",
            )
        )
    return dict(
        revision=run("git", "rev-parse", "HEAD"),
        bank=sha(root / "bank.json"),
        window=WINDOW,
        pilot=PILOT,
        final=FINAL,
        tasks=tasks,
    )


def prepare(root, bank, layouts):
    if run("git", "status", "--porcelain", "-uall"):
        raise ValueError("Prepare from a clean worktree")
    records = json.loads(bank.read_text())
    for item in [*records["frozen"], *records["controls"], *records["test"]]:
        model = Path(item["path"])
        if sha(model) != item["sha256"] or sha(sidecar(model)) != item["sidecar_sha256"]:
            raise ValueError(item["path"])
    if (
        len(records["test"]) != 6
        or len(records["controls"]) != 6
        or len({item["sha256"] for group in records.values() for item in group}) != 15
    ):
        raise ValueError("Expected six controls, six test opponents and three training opponents")
    if {(x["maps"], x["seed"]) for x in records["test"]} != set(product((1, 100), SEEDS)):
        raise ValueError("Missing test opponents")
    root.mkdir(parents=True, exist_ok=False)
    (root / "layouts").mkdir()
    records["layouts"] = {}
    for i in [0, *range(100, 110)]:
        filename = f"jax_ops3_seed_{i:010}.snapshot.npz"
        target = root / "layouts" / filename
        shutil.copyfile(layouts / filename, target)
        records["layouts"][str(i)] = dict(name=filename, sha256=sha(target))
    (root / "bank.json").write_text(json.dumps(records, indent=2) + "\n")
    for part in ("recipes", "jobs", "logs", "states"):
        (root / part).mkdir()
    plan = build(root, write=True)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"{len(plan['tasks'])} new policies, {PILOT * 48000:,} Blue steps each. No jobs submitted.")


def read_plan(root):
    plan = json.loads((root / "plan.json").read_text())
    if run("git", "status", "--porcelain", "-uall"):
        raise ValueError("Use a clean checkout of the recorded revision")
    if build(root) != plan:
        raise ValueError("Training plan or revision changed")
    return plan


def submit(root, gpus, extend):
    plan = read_plan(root)
    start, finish = (PILOT, FINAL) if extend else (0, PILOT)
    if extend:
        if not (root / "jobs" / "initial.tsv").is_file():
            raise ValueError("No initial training stage")
        for index in range(len(plan["tasks"])):
            receipt = root / "states" / f"{index}-{PILOT}.json"
            if not receipt.is_file() or not receipt.with_suffix(".msgpack").is_file():
                raise ValueError("All first-stage checkpoints are required before extension")
    path = root / "jobs" / ("extension.tsv" if extend else "initial.tsv")
    if extend:
        last = (root / "jobs" / "initial.tsv").read_text().splitlines()[-1].split("\t")[0]
        if not last.isdecimal():
            raise ValueError("Invalid initial array")
        if last in run("squeue", "--me", "--noheader", "--format=%F").splitlines():
            raise ValueError("The initial array is still active")
    parent = None
    with path.open("x") as log:
        for end in boundaries(start, finish):
            name = f"ippo-{root.name}-{end}"
            args = [
                "sbatch",
                "--parsable",
                "--partition=community",
                "--gres=gpu:1",
                "--cpus-per-task=8",
                "--mem=48G",
                "--time=02:00:00",
                "--kill-on-invalid-dep=yes",
                f"--array=0-{len(plan['tasks']) - 1}%{gpus}",
                f"--output={root}/logs/%A-%a.log",
                f"--job-name={name}",
                f"--chdir={REPO}",
                f"--dependency=afterok:{parent}" if parent else "--hold",
                str(HERE / "window.sh"),
                str(root),
                str(end),
                sys.executable,
            ]
            job = run(*args).split(";")[0]
            if not job.isdecimal():
                raise ValueError(job)
            if parent is None:
                first = job
            parent = job
            print(job, name, end, sep="\t", file=log, flush=True)
            print(job, name, flush=True)
        if not extend:
            name = f"ippo-{root.name}-score"
            scoring = run(
                "sbatch",
                "--parsable",
                "--partition=community",
                "--gres=gpu:1",
                "--cpus-per-task=6",
                "--mem=36G",
                "--time=01:30:00",
                "--kill-on-invalid-dep=yes",
                f"--array=0-5%{gpus}",
                f"--output={root}/logs/%A-%a.log",
                f"--job-name={name}",
                f"--chdir={REPO}",
                f"--dependency=afterok:{parent}",
                str(HERE / "window.sh"),
                str(root),
                "score",
                sys.executable,
            ).split(";")[0]
            if not scoring.isdecimal():
                raise ValueError(scoring)
            print(scoring, name, "score", sep="\t", file=log, flush=True)
            print(scoring, name, flush=True)
            summary = run(
                "sbatch",
                "--parsable",
                "--partition=community",
                "--cpus-per-task=2",
                "--mem=4G",
                "--time=00:10:00",
                "--kill-on-invalid-dep=yes",
                f"--output={root}/logs/summary-%j.log",
                f"--job-name=ippo-{root.name}-summary",
                f"--chdir={REPO}",
                f"--dependency=afterok:{scoring}",
                str(HERE / "window.sh"),
                str(root),
                "summary",
                sys.executable,
            ).split(";")[0]
            if not summary.isdecimal():
                raise ValueError(summary)
            (root / "jobs" / "summary.txt").write_text(summary + "\n")
            print(summary, "paired summary", flush=True)
    run("scontrol", "release", first)


def scale(root, gpus):
    # Match both the array identifier and trial name before changing a live job.
    active = set(run("squeue", "--me", "--noheader", "--format=%F|%j").splitlines())
    changes = []
    for file in sorted((root / "jobs").glob("*.tsv")):
        for line in file.read_text().splitlines():
            job, name, end = line.split("\t")
            if not job.isdecimal() or (end != "score" and not end.isdecimal()) or name != f"ippo-{root.name}-{end}":
                raise ValueError(line)
            if f"{job}|{name}" in active:
                changes.append(job)
    for job in reversed(changes):
        run("scontrol", "update", f"JobId={job}", f"ArrayTaskThrottle={gpus}")
        print(f"Array {job} now allows up to {gpus} concurrent one-GPU tasks")
    if not changes:
        print("No live arrays for this trial")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for mode in ("prepare", "submit", "extend", "scale"):
        command = sub.add_parser(mode)
        command.add_argument("root", type=Path)
        if mode == "prepare":
            command.add_argument("--bank", required=True, type=Path)
            command.add_argument("--layouts", required=True, type=Path)
        else:
            command.add_argument("--gpus", type=int, choices=(1, 2, 3), required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root.name.replace("-", "").isalnum() and len(root.name) <= 48):
        parser.error("Use a short alphanumeric trial directory name, optionally with hyphens")
    os.umask(0o007)
    if args.action == "prepare":
        prepare(root, args.bank, args.layouts)
        return
    with (root / "jobs/control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.action == "scale":
            scale(root, args.gpus)
        else:
            submit(root, args.gpus, args.action == "extend")


if __name__ == "__main__":
    main()
