"""Compare the radius experiment with attention and classical estimators on identical graphs."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.baselines import hickok, jones
from . import surfaces, train_attention
from .benchmark_radius import CONDITIONS, MODELS, RADII, SEEDS, graphs

ATTENTION = ("gat", "pair_gat")
METHODS = ("zero", "knn", *ATTENTION, "single", "multi", "jones", "hickok")


@lru_cache(maxsize=2)
def attention(name):
    return [train_attention.load(train_attention.WEIGHTS / f"{name}_{s}.pt", expected=name)
            for s in SEEDS]


def predict(xyz):
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        ids, lengths = surfaces.graph(xyz)
        result = {name: np.stack([net.predict(ids, lengths) for net in attention(name)])
                  for name in ATTENTION}
        result["jones"] = jones(xyz)[None]
        result["hickok"] = hickok(ids, lengths)[None]
        return result


def score(truth, pred):
    # Score every initialization before pooling. No averaging or calibration of predictions.
    if pred.ndim != 3 or pred.shape[1:] != truth.shape or not np.isfinite(pred).all():
        raise ValueError("Invalid predictions or missing vertices")
    return float(np.sqrt(np.mean((pred.astype(float) - truth)**2)))


def compare(folder, workers):
    metadata = json.loads((folder / "results.json").read_text())
    if metadata["seeds"] != list(SEEDS) or metadata["radii"] != {k: list(v) for k, v in RADII.items()}:
        raise ValueError("Run the standard radius benchmark before comparing")
    with np.load(folder / "predictions.npz", allow_pickle=False) as file:
        data = {k: file[k] for k in file.files}
    cases = list(graphs())
    if len(cases) != len(data["truth"]):
        raise ValueError("Incomplete benchmark")
    for i, (group, cond, rep, radius, _, truth) in enumerate(cases):
        actual = tuple(data[key][i] for key in ("cohort", "condition", "rep", "radius"))
        if actual != (group, cond, rep, radius):
            raise ValueError(f"Wrong graph order at index {i}")
        np.testing.assert_allclose(data["truth"][i], truth, rtol=0, atol=1.e-12)

    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        rows = []
        for result in pool.map(predict, (record[4] for record in cases)):
            rows.append(result)
            print(f"Scored {len(rows)}/{len(cases)}", flush=True)
    extra = {key: np.stack([row[key] for row in rows], axis=1) for key in rows[0]}
    data.update(extra)
    data["zero"] = np.zeros_like(data["truth"])[None]
    table = []
    for group in ("original", "fresh"):
        for cond in (*CONDITIONS, "all"):
            mask = data["cohort"] == group
            if cond != "all":
                mask &= data["condition"] == cond
            row = {name: score(data["truth"][mask], data[name][:, mask]) for name in METHODS}
            for model in MODELS:
                ref = metadata["results"][group][cond][model]["rmse"]
                np.testing.assert_allclose(row[model], ref, rtol=1.e-7)
            table.append(dict(cohort=group, condition=cond, graphs=int(mask.sum()), **row))
    np.savez_compressed(folder / "baselines.npz", **extra)
    with (folder / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("outputs/radius-benchmark"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    compare(args.folder, args.workers)
