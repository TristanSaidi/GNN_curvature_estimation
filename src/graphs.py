"""Metric graphs. Store lengths in float64 until after geometric preprocessing."""

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected


def metric_edges(x, k, num_ranks, *, sphere_radius=None, disk_K=None, epsilon=None):
    """Directed kNN (or radius) edges and sorted radial features, excluding self."""
    n = len(x)
    m = max(k, num_ranks)
    if not 0 < m < n or min(k, num_ranks) <= 0:
        raise ValueError(f"Need N > max(k, features_max_k) > 0, got {n}, {k}, {num_ranks}")
    if epsilon is not None and epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if disk_K is not None:
        R = 1 / np.sqrt(-disk_K)
        lam = np.sqrt(1 - (x * x).sum(1) / R**2)
        if not np.all(lam > 0):
            raise ValueError("Points must lie inside the Poincare disk")
    else:
        tree = cKDTree(x)

    def arc(length):
        if sphere_radius is None:
            return length
        return 2 * sphere_radius * np.arcsin(np.clip(length / (2 * sphere_radius), 0, 1))

    edge_parts, lengths, ranks = [], [], []
    for start in range(0, n, 256):
        rows = np.arange(start, min(start + 256, n))
        if disk_K is not None:
            # Monotonicity of asinh lets us select neighbors before applying it.
            z = cdist(x[rows], x) / (R * lam[rows, None] * lam[None, :])
            z[np.arange(len(rows)), rows] = np.inf
            nn = np.argpartition(z, m - 1, axis=1)[:, :m]
            vals = np.take_along_axis(z, nn, 1)
            order = np.argsort(vals, axis=1)
            nn = np.take_along_axis(nn, order, 1)
            dist = 2 * R * np.arcsinh(np.take_along_axis(vals, order, 1))
        else:
            dist, nn = tree.query(x[rows], k=m + 1)
            dist, nn = arc(dist[:, 1:]), nn[:, 1:]
        if np.any(dist[:, 0] <= 0):
            raise ValueError("Repeated samples have zero edge length")
        ranks.append(dist[:, :num_ranks])
        if epsilon is None:
            i, j, length = np.repeat(rows, k), nn[:, :k].ravel(), dist[:, :k].ravel()
        elif disk_K is not None:
            ii, j = np.where(z <= np.sinh(epsilon / (2 * R)))
            i, length = rows[ii], 2 * R * np.arcsinh(z[ii, j])
        else:
            d = arc(cdist(x[rows], x))
            d[np.arange(len(rows)), rows] = np.inf
            ii, j = np.where(d <= epsilon)
            i, length = rows[ii], d[ii, j]
        edge_parts.append(np.stack([i, j]))
        lengths.append(length)
    return np.hstack(edge_parts), np.concatenate(lengths), np.vstack(ranks)


def symmetric_graph(edge_index, edge_attr, n):
    """Take the union of directed neighbors, preserving reciprocal distances."""
    edges, lengths = to_undirected(
        edge_index.long(), edge_attr.double().reshape(-1), num_nodes=n, reduce="mean"
    )
    if not torch.all(torch.isfinite(lengths) & (lengths > 0)):
        raise ValueError("Expected finite positive edge lengths")
    return csr_matrix((lengths.numpy(), edges.numpy()), shape=(n, n))


def build_graph(
    x,
    scalar,
    k,
    features_max_k,
    *,
    sphere_radius=None,
    disk_K=None,
    epsilon=None,
    features="nbr_distances",
    rmax=None,
):
    edges, lengths, ranks = metric_edges(
        x, k, features_max_k, sphere_radius=sphere_radius, disk_K=disk_K, epsilon=epsilon
    )
    n = len(x)
    if features == "nbr_distances":
        node_x = np.column_stack((np.zeros(n), ranks))
    elif features in ("ball_ratios", "e_radius"):
        # Keep the original volume/histogram options using the same metric graph.
        from scipy.sparse.csgraph import shortest_path

        from src.curvature import scalar_curvature_est

        adj = csr_matrix((lengths, edges), shape=(n, n))
        dist = shortest_path(adj, directed=False)
        if features == "e_radius":
            if rmax is None or rmax <= 0:
                raise ValueError("e_radius requires positive rmax")
            bins = np.linspace(0, rmax, features_max_k + 1)
            node_x = np.array([np.histogram(row, bins=bins)[0] / n for row in dist])
        else:
            # Vectorized biweight KDE with Scott's bandwidth, as in src.curvature.
            h = n ** (-1 / 6)
            density = 3 / (np.pi * h * h) * np.mean(np.maximum(1 - (dist / h) ** 2, 0) ** 2, axis=1)
            sce = scalar_curvature_est(n=2, Rdist=dist, density=density, verbose=False)
            if rmax is None:
                node_x = np.stack([sce.ball_ratios(i, max_k=features_max_k)[1] for i in range(n)])
            else:
                if rmax <= 0:
                    raise ValueError("rmax must be positive")
                grid = np.linspace(0, rmax, features_max_k)
                node_x = np.array(
                    [np.interp(grid, *sce.ball_ratios(i, max_k=n - 1)) for i in range(n)]
                )
    else:
        raise ValueError(f"Unknown feature type {features}")
    return Data(
        x=torch.from_numpy(node_x),
        edge_index=torch.from_numpy(edges).long(),
        edge_attr=torch.from_numpy(lengths).double().view(-1, 1),
        y=torch.as_tensor(scalar, dtype=torch.float64).reshape(n, 1),
        radius=torch.from_numpy(ranks[:, -1].copy()),
    )
