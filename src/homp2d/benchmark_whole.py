"""Evaluate fixed whole-graph fits. No tuning, augmentation or postprocessing."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import surfaces
from .whole import DEFAULT, WholeHOMP
from .train_whole import FOLDS


def metrics(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if pred.shape != y.shape or not np.isfinite(pred).all():
        raise ValueError("Expected one finite prediction per target")
    mse = np.mean((y - pred)**2)
    result = {"n": len(y), "rmse": float(np.sqrt(mse)),
              "zero_rmse": float(np.sqrt(np.mean(y**2)))}
    if np.ptp(y) > 0:
        result["r2"] = float(1 - mse / y.var())
    if y.min() < 0 < y.max():
        result["sign_accuracy"] = float(np.mean(np.sign(y) == np.sign(pred)))
    return result


def load_fold(args, fold):
    path = args.weights / f"{fold}_{args.seed}.pt"
    meta = torch.load(path, weights_only=True, map_location="cpu")
    if (meta["fold"] != fold or meta["seed"] != args.seed or
            tuple(meta["families"]) != FOLDS[fold] or "torus" in meta["families"]):
        raise ValueError(f"Unexpected split in {path}")
    return WholeHOMP.load(path)


def demo(args):
    from src.trainers.homp import graphs

    models = {name: load_fold(args, name) for name in FOLDS}
    result = {}
    for name, truth, ids, lengths, data in graphs(args.data_dir / "val"):
        fold = {"torus": "torus", "poincare": "disk", "sphere": "sphere"}[name.split("_")[0]]
        y = truth.numpy()
        held = models[fold].predict(ids, lengths)
        strict = models["all"].predict(ids, lengths)
        result[name] = {"fold": fold, "held_out": metrics(y, held), "all_held_out": metrics(y, strict)}
        np.savez(args.out / f"{name}.npz", truth=y, coords=data["coords"], held_out=held, all_held_out=strict)
    return result


def fresh(args):
    # Fresh, uniform area samples. No graph from the historical benchmark.
    model = load_fold(args, "torus")
    result = {}
    for j, radius in enumerate((1.8, 2.2, 2.6)):
        rng = np.random.default_rng([98421, j])
        uv, _ = surfaces.design(rng, 5000, "uniform", R=radius)
        xyz = surfaces.points(uv, R=radius)
        y = 2 * np.cos(uv[:, 0]) / (radius + np.cos(uv[:, 0]))
        pred = model.predict(*surfaces.graph(xyz))
        name = f"fresh_torus_{radius}"
        result[name] = metrics(y, pred)
        np.savez(args.out / f"{name}.npz", truth=y, coords=xyz, whole=pred)
    return result


def confirmation(args):
    from .verify import CONDITIONS, SPLITS

    model = load_fold(args, "torus")
    draws = SPLITS["confirmation"]
    records = {k: [] for k in CONDITIONS}

    def collect(tag, ids, d, truth, roots):
        key = "F" if tag.startswith("field") else tag[-1]
        # The graph is processed in full. Only the evaluation uses the query mask.
        pred = model.predict(ids, d)
        records[key].append(np.column_stack((truth[roots], pred[roots])))

    for j in draws:
        surfaces.test_case(j, collect)
        surfaces.field_case(j, collect)
        print(f"Confirmation draw {j - draws.start + 1}/{len(draws)}", flush=True)

    result = {}
    with np.load(Path(__file__).with_name("reference.npz")) as ref:
        for key, label in CONDITIONS.items():
            y, pred = np.concatenate(records[key]).T
            reference = ref[key][list(draws)].reshape(-1, 4)
            np.testing.assert_allclose(y, reference[:, 0], atol=1e-10, rtol=0)
            result[label] = {"whole": metrics(y, pred), "archived": metrics(y, reference[:, 2])}
    # The last condition interleaves three surfaces. Report its torus subset separately.
    y, pred = np.concatenate(records["F"][::3]).T
    result["varying noise, torus only"] = {"whole": metrics(y, pred)}
    np.savez(args.out / "confirmation.npz", **{k: np.stack(rows) for k, rows in records.items()})
    return result


def main():
    experiments = {"demo": demo, "fresh": fresh, "confirmation": confirmation}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=experiments, nargs="+", default=["demo", "fresh"])
    parser.add_argument("--weights", type=Path, default=DEFAULT.parent)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--out", type=Path, default=Path("outputs/whole-eval"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.split:
            result = experiments[name](args)
            report = json.dumps(result, indent=2, allow_nan=False)
            print(report, flush=True)
            (args.out / f"{name}.json").write_text(report + "\n")


if __name__ == "__main__":
    main()
