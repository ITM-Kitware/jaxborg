"""Freeze archived Blue model and topology inputs for the ITM study."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return Path(path).read_text()


def retain(source, target, expected=None):
    path = Path(source).resolve()
    target.mkdir(parents=True, exist_ok=True)
    destination = target / path.name
    if destination.exists():
        raise FileExistsError(destination)
    shutil.copyfile(path, destination)
    source_hash = digest(path)
    if digest(destination) != source_hash or (expected is not None and source_hash != expected):
        raise ValueError(f"Input failed archived identity check: {path}")
    return {"path": str(destination), "sha256": source_hash, "archive_source": str(path)}


def prepare(root, source_path):
    design = json.loads(read(HERE / "design.json"))
    source = json.loads(read(source_path))
    root.mkdir(exist_ok=False)
    for role in ("logs", "inputs", "results", "runs"):
        (root / role).mkdir()
    for name in ("protocol.json", "design.json"):
        shutil.copyfile(HERE / name, root / "inputs" / name)
    models = []
    for name in design["checkpoints"]:
        model = next(item for item in source["policies"] if item["id"] == name)
        dest = root / "inputs" / "policies" / name
        model_recipe = retain(model["effective_recipe"], dest)
        models.append(
            {
                "id": name,
                "producer": model["producer"],
                "bundle": model["bundle"],
                "effective_recipe": model_recipe,
                **{role: retain(model[role]["path"], dest, model[role]["sha256"]) for role in ("model", "sidecar")},
            }
        )
    layouts = []
    for name in design["reserved_layouts"]:
        topology = next(item for item in source["topologies"] if item["label"] == name)
        dest = root / "inputs" / "topologies" / name
        layouts.append({"label": name, **retain(topology["path"], dest, topology["sha256"])})
    manifest = {
        "archive_manifest": str(source_path),
        "archive_manifest_sha256": digest(source_path),
        "policy_training_replicates": len(models),
        "policies": models,
        "threshold": design["threshold"],
        "horizon": design["horizon"],
        "protocol_sha256": digest(HERE / "protocol.json"),
        "design_sha256": digest(HERE / "design.json"),
        "smoke": {"topologies": layouts[:1], "seeds": [design["smoke_episode_root"]]},
        "formal": {"topologies": layouts, "seeds": design["formal_episode_roots"]},
    }
    with (root / "inputs" / "manifest.json").open("x") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path, required=True, help="Archived input manifest")
    args = parser.parse_args()
    prepare(args.root.resolve(), args.archive.resolve())
