"""Regenerate the 2D HOMP test graphs and compare individual predictions with the archive."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import surfaces
from .model import SELECTED, WEIGHTS, SurfaceHOMP, encode

CONDITIONS = {"G": "geodesic", "D": "noisy geodesic", "C": "chord",
              "X": "noisy chord", "F": "varying noise"}
SPLITS = {"confirmation": range(36, 54), "original": range(36)}


@lru_cache(maxsize=1)
def models():
    nets = [SurfaceHOMP(path) for path in
            (WEIGHTS / "joint_wide_47.pt", SELECTED, WEIGHTS / "joint_wide_71.pt")]
    if [model.seed for model in nets] != [47, 53, 71]:
        raise ValueError("Unexpected checkpoint order")
    return nets


@torch.no_grad()
def replay(j):
    torch.set_num_threads(1)
    predictions = {}

    def predict(tag, ids, lengths, truth, roots):
        key = "F" if tag.startswith("field") else tag[-1]
        x, d = encode(ids, lengths, roots)
        estimates = [model(x, d).numpy() for model in models()]
        predictions[key] = np.column_stack([truth[roots], *estimates])

    with threadpool_limits(limits=1, user_api="blas"):
        surfaces.test_case(j, predict)
        surfaces.field_case(j, predict)
    return predictions


def rmse(rows):
    errors = rows[:, 1:] - rows[:, :1]
    return np.sqrt([np.mean(errors[:, 1] ** 2), np.mean(errors ** 2)])


def verify(split, workers):
    draws = SPLITS[split]
    records = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for i, result in enumerate(pool.map(replay, draws), 1):
            records.append(result)
            print(f"{split}: {i}/{len(draws)} graphs per condition", flush=True)

    # Reference columns are truth, seed 47, selected seed 53, seed 71.
    with np.load(Path(__file__).with_name("reference.npz")) as ref:
        print("Condition         Selected     Pooled    Max absolute prediction error")
        for key, label in CONDITIONS.items():
            actual = np.concatenate([record[key] for record in records])
            expected = ref[key][list(draws)].reshape(-1, 4)
            selected, pooled = rmse(actual)
            delta = np.max(np.abs(actual[:, 1:] - expected[:, 1:]))
            print(f"{label:16} {selected:10.6f} {pooled:10.6f} {delta:12.3g}", flush=True)
            np.testing.assert_allclose(actual[:, 0], expected[:, 0], atol=1e-10, rtol=0)
            np.testing.assert_allclose(actual[:, 1:], expected[:, 1:], atol=3e-5, rtol=3e-5)
            np.testing.assert_allclose(rmse(actual), rmse(expected), atol=1e-5, rtol=0)
    print(f"Verified {len(draws) * 24 * len(CONDITIONS) * 3:,} predictions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=[*SPLITS, "both"], default="confirmation")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    for split in SPLITS if args.split == "both" else [args.split]:
        verify(split, args.workers)
