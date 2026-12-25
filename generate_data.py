"""Generate independent full graphs before extracting rooted neighborhoods."""

import argparse
from pathlib import Path

import numpy as np
import torch

from src import manifold as M
from src.graphs import build_graph


def _size(N, density, area):
    return int(area * density) if density is not None else int(N)


def _finish(
    x,
    y,
    interior,
    family,
    metric,
    k,
    epsilon,
    features_max_k,
    device,
    path,
    features,
    rmax,
    **kwargs,
):
    graph = build_graph(
        x,
        np.broadcast_to(y, (len(x),)).copy(),
        k,
        features_max_k,
        epsilon=epsilon,
        features=features,
        rmax=rmax,
        **kwargs,
    )
    graph.interior = torch.as_tensor(interior, dtype=torch.bool)
    if path is not None:
        # Use a weights_only-compatible format. No pickled PyG objects required.
        torch.save(
            {
                "version": 2,
                "graph": graph.to_dict(),
                "coords": torch.from_numpy(x),
                "family": family,
                "metric": metric,
                "features": features,
            },
            path,
        )
    return graph.to(device), x


def create_poincare_dataset(
    N,
    sampling_density,
    K,
    k,
    epsilon,
    Rh,
    features_max_k=20,
    device="cpu",
    path=None,
    features="nbr_distances",
    rmax=None,
):
    n = _size(N, sampling_density, M.PoincareDisk.area(Rh, K))
    x = M.PoincareDisk.sample(n, K, Rh)
    R = 1 / np.sqrt(-K)
    rad = 2 * R * np.arctanh(np.linalg.norm(x, axis=1) / R)
    return _finish(
        x,
        2 * K,
        rad < 0.85 * Rh,
        "poincare",
        "intrinsic",
        k,
        epsilon,
        features_max_k,
        device,
        path,
        features,
        rmax,
        disk_K=K,
    )


def create_sphere_dataset(
    R,
    N,
    sampling_density,
    k,
    epsilon,
    d=2,
    features_max_k=20,
    device="cpu",
    path=None,
    features="nbr_distances",
    rmax=None,
    metric="intrinsic",
):
    if R <= 0 or d != 2 or metric not in ("intrinsic", "chord"):
        raise ValueError("Expected a two-sphere of positive radius and a valid metric")
    n = _size(N, sampling_density, M.Sphere.S2_area(R))
    x = M.Sphere.sample(n, d, R=R)
    return _finish(
        x,
        2 / R**2,
        np.ones(n, bool),
        "sphere",
        metric,
        k,
        epsilon,
        features_max_k,
        device,
        path,
        features,
        rmax,
        sphere_radius=R if metric == "intrinsic" else None,
    )


def create_euclidean_dataset(
    N,
    sampling_density,
    d,
    rad,
    k,
    epsilon,
    features_max_k=20,
    device="cpu",
    path=None,
    features="nbr_distances",
    rmax=None,
):
    if d != 2 or rad <= 0:
        raise ValueError("Expected a disk of positive radius")
    n = _size(N, sampling_density, M.Euclidean.R2_area(rad))
    x = M.Euclidean.sample(n, d, R=rad)
    return _finish(
        x,
        0.0,
        np.linalg.norm(x, axis=1) < 0.85 * rad,
        "euclidean",
        "intrinsic",
        k,
        epsilon,
        features_max_k,
        device,
        path,
        features,
        rmax,
    )


def create_torus_dataset(
    inner_radius,
    outer_radius,
    N,
    sampling_density,
    k,
    epsilon,
    features_max_k=20,
    device="cpu",
    path=None,
    features="nbr_distances",
    rmax=None,
):
    if not 0 < inner_radius < outer_radius:
        raise ValueError("Expected 0 < inner_radius < outer_radius")
    n = _size(N, sampling_density, M.Torus.area(inner_radius, outer_radius))
    x, theta = M.Torus.sample(n, inner_radius, outer_radius)
    y = M.Torus.exact_curvatures(theta, inner_radius, outer_radius)
    return _finish(
        x,
        y,
        np.ones(n, bool),
        "torus",
        "chord",
        k,
        epsilon,
        features_max_k,
        device,
        path,
        features,
        rmax,
    )


def create_hyperbolic_dataset(
    N,
    sampling_density,
    k,
    epsilon,
    features_max_k=20,
    device="cpu",
    path=None,
    features="nbr_distances",
    rmax=None,
):
    # Sample accepts |u| <= B/2 by default. Use the area of that same region.
    n = _size(N, sampling_density, M.Hyperboloid.area(a=2, c=1, B=1))
    x = M.Hyperboloid.sample(n)
    return _finish(
        x,
        M.Hyperboloid.S(x[:, 2]),
        np.abs(x[:, 2]) < 0.85,
        "hyperboloid",
        "chord",
        k,
        epsilon,
        features_max_k,
        device,
        path,
        features,
        rmax,
    )


def create_paraboloid_dataset(
    N,
    k,
    epsilon,
    a,
    b,
    features_max_k=20,
    device="cpu",
    path=None,
    features="nbr_distances",
    rmax=None,
    sampling_density=None,
):
    if not a > 0 > b:
        raise ValueError("Expected a positive and b negative")
    n = _size(N, sampling_density, M.saddle_area(a, b))
    x, y = M.paraboloid(n=n, a=a, b=b)
    return _finish(
        x,
        y,
        np.max(np.abs(x[:, :2]), axis=1) < 0.85,
        "saddle",
        "chord",
        k,
        epsilon,
        features_max_k,
        device,
        path,
        features,
        rmax,
    )


FAMILIES = {
    "poincare": create_poincare_dataset,
    "sphere": create_sphere_dataset,
    "euclidean": create_euclidean_dataset,
    "torus": create_torus_dataset,
    "saddle": create_paraboloid_dataset,
    "hyperboloid": create_hyperbolic_dataset,
}


def configurations(split):
    """Different curvatures and shape parameters across splits, fresh clouds throughout."""
    magnitudes = {
        "train": np.arange(0.25, 2.01, 0.25),
        "val": [0.375, 1.875],
        "test": [0.625, 1.625],
    }[split]
    for value in magnitudes:
        yield "poincare", {"K": -value, "Rh": 2}
        yield "sphere", {"R": 1 / np.sqrt(value)}
    yield "euclidean", {"d": 2, "rad": 2.0}
    yield "hyperboloid", {}
    shapes = {"train": [0.7, 1.0, 1.3], "val": [0.85], "test": [1.15]}[split]
    for t in shapes:
        yield "torus", {"inner_radius": t, "outer_radius": 2.0}
        yield "saddle", {"a": t, "b": -1.0}


def generate(
    output_dir,
    *,
    families,
    repeats,
    density_range,
    sampling_density,
    N,
    seed,
    sphere_metric="intrinsic",
    **graph_args,
):
    if repeats <= 0 or not (0 < density_range[0] <= density_range[1]):
        raise ValueError("Choose positive repeats and an ordered positive density range")
    if sampling_density is not None and sampling_density <= 0:
        raise ValueError("sampling_density must be positive")
    out = Path(output_dir)
    if any(out.glob("*/*.pt")):
        raise FileExistsError("Choose an empty output directory to avoid mixing graph splits")
    density_rng = np.random.default_rng(seed)
    np.random.seed(seed)
    for split in ("train", "val", "test"):
        folder = out / split
        folder.mkdir(exist_ok=True, parents=True)
        for rep in range(repeats):
            # Cross each density draw with every geometry, avoiding chance correlations.
            rho = sampling_density
            if rho is None and N is None:
                rho = density_rng.uniform(*density_range)
            for j, (family, params) in enumerate(configurations(split)):
                if family not in families:
                    continue
                if family == "sphere":
                    params["metric"] = sphere_metric
                path = folder / f"{family}_{j:02d}_{rep:02d}.pt"
                graph, _ = FAMILIES[family](
                    N=N, sampling_density=rho, path=path, **params, **graph_args
                )
                print(f"{path}  N={graph.num_nodes}  density={rho}  {params}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", default="data")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--N", type=int, help="Fixed count control (confounds area and density)")
    size.add_argument("--sampling_density", type=float)
    size.add_argument("--density_range", type=float, nargs=2, default=(50.0, 100.0))
    parser.add_argument("--families", nargs="+", choices=list(FAMILIES), default=list(FAMILIES))
    parser.add_argument("--sphere_metric", choices=["intrinsic", "chord"], default="intrinsic")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=11202022)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--epsilon", type=float)
    parser.add_argument("--features_max_k", type=int, default=20)
    parser.add_argument(
        "--features", choices=["nbr_distances", "ball_ratios", "e_radius"], default="nbr_distances"
    )
    parser.add_argument("--rmax", type=float)
    generate(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
