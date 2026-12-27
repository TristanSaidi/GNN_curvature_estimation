"""Replay kNN, single-radius and multiscale HOMP on matched torus graphs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from . import surfaces, train_attention
from .attention_data import FAMILIES
from .benchmark_attention import CONDITIONS, cases, statistics
from .radius import RADII, WEIGHTS, RadiusHOMP, neighborhoods
from .train_radius import SEEDS

MODELS = ("knn", "single", "multi")
FRESH_RADII = (1.9, 2.3, 2.5)


def graphs():
    for record in cases():
        yield "original", *record
    # Fresh major radii and random draws. Clean and noisy share latent vertices.
    for index, radius in enumerate(FRESH_RADII):
        for condition in CONDITIONS:
            wave = condition == "wave"
            rng = np.random.default_rng([761302, index, int(wave)])
            uv, _ = surfaces.design(rng, 5000, "wave" if wave else "uniform", R=radius)
            x = surfaces.points(uv, R=radius)
            truth = 2 * np.cos(uv[:, 0]) / (radius + np.cos(uv[:, 0]))
            if condition == "noise":
                x += rng.normal(0, .02, x.shape)
            yield "fresh", condition, 0, radius, x, truth


def checkpoint(name, seed, weights):
    if name == "knn":
        path = train_attention.WEIGHTS / f"control_{seed}.pt"
        model = train_attention.load(path, expected="control")
    else:
        path = weights / f"{name}_{seed}.pt"
        model = RadiusHOMP.load(path)
        if model.radii != RADII[name]:
            raise ValueError(f"Wrong radii in {path}")
    item = torch.load(path, map_location="cpu", weights_only=True)
    best = min(item["history"], key=lambda row: row["selection"])
    if (item["seed"] != seed or item["families"] != FAMILIES or item["epochs"] != 40
            or item["chosen"] != best["epoch"] or len(item["history"]) != item["epochs"]
            or item["model"] != ("control" if name == "knn" else name)):
        raise ValueError(f"Wrong split, seed, budget or selection in {path}")
    return model, best["selection"]


def summarize(arrays):
    report = {}
    for cohort in ("original", "fresh"):
        report[cohort] = {}
        for condition in (*CONDITIONS, "all"):
            mask = arrays["cohort"] == cohort
            if condition != "all":
                mask &= arrays["condition"] == condition
            y = arrays["truth"][mask].astype(float)
            row = {"graphs": len(y), "zero_rmse": float(np.sqrt(np.mean(y**2)))}
            mse = {}
            for name in MODELS:
                p = arrays[name][:, mask].astype(float)
                m = statistics(y.flatten(), p.reshape(len(p), -1))
                mse[name] = np.mean((p - y)**2, axis=-1)
                m["negative_recall_by_seed"] = (p[:, y < 0] < 0).mean(1).tolist()
                m["correlation"] = float(np.mean([np.corrcoef(t, a)[0, 1]
                                                  for run in p for t, a in zip(y, run)]))
                row[name] = m
            row["wins_by_seed"] = (mse["multi"] < mse["single"]).sum(1).tolist()
            row["wins_vs_knn"] = int(np.sum(mse["multi"] < mse["knn"]))
            report[cohort][condition] = row
    return report


@torch.inference_mode()
def run(weights, out):
    nets = {name: [] for name in MODELS}
    selection = {name: [] for name in MODELS}
    for name in MODELS:
        for seed in SEEDS:
            model, score = checkpoint(name, seed, weights)
            nets[name].append(model)
            selection[name].append(score)
    print("Mean validation RMSE", {k: np.mean(v).item() for k, v in selection.items()}, flush=True)

    records = {key: [] for key in ("truth", "cohort", "condition", "rep", "radius", "degree", *MODELS)}
    for cohort, cond, rep, radius, xyz, y in graphs():
        # Both radius models see the very same outer graph, including edges beyond k=256.
        distances = cdist(xyz, xyz)
        ids = np.broadcast_to(np.arange(len(xyz)), distances.shape)
        levels = neighborhoods(ids, distances, RADII["multi"])
        del distances, ids
        ids, lengths = surfaces.graph(xyz)
        records["knn"].append([net.predict(ids, lengths) for net in nets["knn"]])
        records["single"].append([net(levels[-1:]).numpy() for net in nets["single"]])
        records["multi"].append([net(levels).numpy() for net in nets["multi"]])
        records["degree"].append([e.degree.numpy().mean() for e in levels])
        records["truth"].append(y)
        records["cohort"].append(cohort)
        records["condition"].append(cond)
        records["rep"].append(rep)
        records["radius"].append(radius)
        print(f"Graph {len(records['truth'])}/36", cohort, cond, radius, flush=True)

    arrays = {key: np.asarray(value) for key, value in records.items()}
    for name in MODELS:
        arrays[name] = arrays[name].transpose(1, 0, 2)
    results = summarize(arrays)
    report = dict(seeds=SEEDS, radii=RADII, validation=selection, results=results)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions.npz", **arrays)
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for cohort, grouping in results.items():
        for label, row in grouping.items():
            print(cohort, label, {k: round(row[k]["rmse"], 4) for k in MODELS},
                  "multiscale wins vs single", row["wins_by_seed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--out", type=Path, default=Path("outputs/radius-benchmark"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.weights, args.out)
