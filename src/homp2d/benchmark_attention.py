"""Compare architectures on identical held-out tori after non-torus checkpoint selection."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import surfaces
from .train_attention import MODELS, WEIGHTS, load
from .whole import WholeHOMP

SEEDS = (47, 53, 71)
CONDITIONS = ("uniform", "noise", "wave")
RADII = (1.8, 2.2, 2.6)


def cases():
    """Clean/noisy pairs share latent points. The wave sample is independent."""
    for rep in range(3):
        for index, radius in enumerate(RADII):
            for condition in CONDITIONS:
                density = "wave" if condition == "wave" else "uniform"
                rng = np.random.default_rng([290781, rep, index, int(density == "wave")])
                uv, _ = surfaces.design(rng, 5000, density, R=radius)
                x = surfaces.points(uv, R=radius)
                truth = 2 * np.cos(uv[:, 0]) / (radius + np.cos(uv[:, 0]))
                if condition == "noise":
                    x += rng.normal(0, 0.02, x.shape)
                yield condition, rep, radius, x, truth


def statistics(y, values):
    # Average squared errors across node-seed pairs before taking the root.
    # Do not average predictions, calibrate on the test set or pick the best test seed.
    y = np.asarray(y, dtype=float)
    predictions = np.atleast_2d(np.asarray(values, dtype=float))
    if predictions.shape[1:] != y.shape or not np.isfinite(predictions).all():
        raise ValueError("Incomplete predictions")
    err = (predictions - y)**2
    return dict(rmse=float(np.sqrt(err.mean())),
                per_seed_rmse=np.sqrt(err.mean(1)).tolist(),
                negative_recall=float((predictions[:, y < 0] < 0).mean()),
                positive_recall=float((predictions[:, y > 0] > 0).mean()))


def summarize(arrays, seeds):
    report = {}
    for condition in CONDITIONS:
        rows = arrays["conditions"] == condition
        y = arrays["truth"][rows].flatten()
        result = {"nodes": len(y), "zero_rmse": float(np.sqrt(np.mean(y**2)))}
        for name in ("original", "jones", *MODELS):
            pred = arrays[name][:, rows].reshape(len(arrays[name]), -1)
            result[name] = statistics(y, pred)
        report[condition] = result
    return {"seed_order": list(seeds), "results": report}


def run(weights, out, seeds):
    from src.baselines import jones

    models = {}
    selection = {}
    for name in MODELS:
        models[name] = []
        selection[name] = []
        for seed in seeds:
            path = weights / f"{name}_{seed}.pt"
            meta = torch.load(path, weights_only=True, map_location="cpu")
            if meta["model"] != name or meta["seed"] != seed:
                raise ValueError(f"Incorrect model in {path}")
            best = min(meta["history"], key=lambda row: row["selection"])
            if meta["chosen"] != best["epoch"]:
                raise ValueError("Checkpoint selection mismatch")
            selection[name].append(best["selection"])
            models[name].append(load(path))
    # Fix the ranking of all matched models before generating the first test graph.
    selected = min(selection, key=lambda name: np.mean(selection[name]))
    print("Selection RMSE by initialization", selection, "selected", selected, flush=True)
    models["original"] = [WholeHOMP.load()]
    records = {key: [] for key in ("truth", "conditions", "radii", "rep", "jones", *models)}
    for condition, rep, radius, xyz, y in cases():
        ids, lengths = surfaces.graph(xyz)
        for name, group in models.items():
            records[name].append([net.predict(ids, lengths) for net in group])
        # Comparison only. None of the neural networks receive coordinates or baseline outputs.
        records["jones"].append([jones(xyz)])
        records["truth"].append(y)
        records["conditions"].append(condition)
        records["radii"].append(radius)
        records["rep"].append(rep)
        print(f"Completed graph {len(records['rep'])}/27", flush=True)
    arrays = {key: np.asarray(value) for key, value in records.items()}
    for name in (*models, "jones"):
        arrays[name] = arrays[name].transpose(1, 0, 2)
    report = summarize(arrays, seeds)
    report.update(selection_rmse=selection, selected=selected)
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / "predictions.npz", **arrays)
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for label, row in report["results"].items():
        print(label, {name: round(row[name]["rmse"], 5) for name in (*models, "jones")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--out", type=Path, default=Path("outputs/attention-benchmark"))
    parser.add_argument("--seed", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.weights, args.out, args.seed)
