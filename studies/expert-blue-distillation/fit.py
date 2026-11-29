"""Fit matched small Blue actors to teacher probabilities and sampled actions."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from native import actor, contract


def load_stream(root, seed, name):
    directory = root / str(seed)
    evidence = json.loads((directory / "summary.json").read_text())
    if evidence["seed"] != seed or evidence["stage"] != "collect":
        raise ValueError(f"Wrong teacher trace for seed {seed}")
    path = directory / f"{name}.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != evidence["trace_sha256"][path.name]:
        raise ValueError(f"Trace digest mismatch for {path}")
    with np.load(path, allow_pickle=False) as archive:
        mask = archive["mask"].astype(np.bool_)
        keep = mask.sum(1) > 1
        values = tuple(archive[field][keep] for field in ("obs", "mask", "prob", "action"))
    _, legal, prob, sampled = values
    if not np.all(legal[np.arange(len(sampled)), sampled]) or not np.allclose(prob.sum(1), 1):
        raise ValueError(f"Invalid probability or sampled action in {path}")
    return values


def load_dataset(root, seeds, name, device):
    rows = [load_stream(root, seed, name) for seed in seeds]
    return tuple(torch.as_tensor(np.concatenate(field), device=device) for field in zip(*rows, strict=True))


def log_prob(model, inputs, legal):
    logits = model(inputs).masked_fill(~legal, torch.finfo(inputs.dtype).min)
    return logits.log_softmax(dim=-1)


def fit(training, validation, cfg, method, device):
    inputs, mask, probs, sampled = training
    if not len(inputs):
        raise ValueError("No genuine training decisions")
    torch.manual_seed(cfg["fit_seed"])
    model = actor(inputs.shape[1], mask.shape[1], cfg["hidden_width"]).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    for _ in range(cfg["epochs"]):
        order = torch.randperm(len(inputs), device=device)
        for batch in order.split(cfg["batch_size"]):
            scores = log_prob(model, inputs[batch], mask[batch])
            if method == "soft":
                loss = -(probs[batch] * scores).sum(dim=-1).mean()
            else:
                loss = torch.nn.functional.nll_loss(scores, sampled[batch])
            optim.zero_grad()
            loss.backward()
            optim.step()
    with torch.no_grad():
        x, legal, teacher, action = validation
        scores = log_prob(model, x, legal)
        kl = (teacher * (teacher.clamp_min(1e-20).log() - scores)).sum(-1)
        result = {
            "training_decisions": len(inputs),
            "validation_decisions": len(x),
            "mean_teacher_kl": float(kl.mean()),
            "mean_sampled_nll": float(torch.nn.functional.nll_loss(scores, action)),
        }
    return model, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    cfg = contract()
    if args.device == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError("The fit requires exactly one allocated CUDA device")
    start = time.perf_counter()
    args.output.mkdir()
    result = {}
    names = [f"blue_agent_{index}_{skill}" for index in range(5) for skill in ("investigate", "recover")]
    for method in ("soft", "sampled"):
        weights = {}
        result[method] = {}
        for name in names:
            training = load_dataset(args.data, cfg["train_seeds"], name, args.device)
            validation = load_dataset(args.data, cfg["validation_seeds"], name, args.device)
            if not len(validation[0]):
                raise ValueError(f"No held-out decisions for {name}")
            model, metrics = fit(training, validation, cfg, method, args.device)
            weights.update({f"{name}.{key}": value.cpu().numpy() for key, value in model.state_dict().items()})
            result[method][name] = metrics
        path = args.output / f"{method}.npz"
        np.savez_compressed(path, **weights)
        result[method]["weights_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    result["device"] = args.device
    result["torch"] = torch.__version__
    result["elapsed_seconds"] = time.perf_counter() - start
    (args.output / "fit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
