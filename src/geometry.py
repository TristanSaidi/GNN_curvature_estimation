"""Rooted triangles and four-cliques from a matrix of observed edge lengths.

All lengths here have already been divided by one root-specific scale.
Neither coordinates nor ground truth are inputs to this module.
"""

from functools import lru_cache
from itertools import combinations

import numpy as np
import torch


@lru_cache(maxsize=64)
def _triples(n):
    return np.asarray(list(combinations(range(n), 3)), dtype=np.int64).reshape(-1, 3)


def _triangle_features(r, d, triples):
    """Three root triangles per quadruple, invariant to exchanging the two rays."""
    a, b = triples, triples[:, [1, 2, 0]]
    u, v, w = r[a], r[b], d[a, b]
    cos = (u * u + v * v - w * w) / (2 * u * v)
    tri = np.stack((np.minimum(u, v), np.maximum(u, v), w, cos), axis=-1)
    # cos(theta_K) = cos(theta_0) - K*u*v*sin(theta_0)^2/6 + O(K^2).
    slope = -u * v * (1 - cos * cos) / 6
    det = 1 + 2 * cos.prod(1) - (cos * cos).sum(1)
    cofactors = cos[:, [1, 2, 0]] * cos[:, [2, 0, 1]] - cos
    deriv = 2 * (cofactors * slope).sum(1)
    return tri, det, deriv


def _chord_fit(r, d):
    """Estimate scalar curvature on R^3 surfaces via a distance-only local graph fit."""
    # Greedy clique in radial order. Missing graph edges are not Euclidean chords.
    ids = []
    for i in range(len(r)):
        if np.all(d[i, ids] > 0):
            ids.append(i)
    if len(ids) < 5:
        return None
    sq = r[ids] ** 2
    gram = (sq[:, None] + sq[None, :] - d[np.ix_(ids, ids)] ** 2) / 2
    val, vec = np.linalg.eigh(gram)
    if val[-2] <= 1e-6 * val[-1]:
        return None
    # Recover coordinates relative to the root up to orthogonal transformations.
    x, y, z = (vec[:, -1:-4:-1] * np.sqrt(val[-1:-4:-1].clip(0))).T
    design = np.column_stack([x, y, x * x / 2, x * y, y * y / 2])
    coef, _, rank, _ = np.linalg.lstsq(design, z, rcond=1.0e-4)
    if rank < 5:
        return None
    p, q, xx, xy, yy = coef
    return 2 * (xx * yy - xy**2) / (1 + p * p + q * q) ** 2


def motifs(r, d, scales, limit, metric):
    """Pack bounded groups of rooted four-cliques per scale for PyG batching.

    r is sorted by distance. d gives lengths among those neighbors, zero for
    absent edges. Angular defects and derivatives are computed in float64.
    """
    if metric not in ("chord", "intrinsic"):
        raise ValueError("Expected chord or intrinsic lengths")
    shape = (len(scales), limit)
    tri = np.zeros((*shape, 3, 4))
    quad = np.zeros((*shape, 3))
    mask = np.zeros(shape, bool)
    prior = np.zeros(len(scales))
    valid = np.zeros(len(scales), bool)
    for j, k in enumerate(scales):
        n = min(k, len(r))
        ids = _triples(n)
        ids = ids[(d[ids, ids[:, [1, 2, 0]]] > 0).all(1)]
        if not len(ids):
            continue
        features, det, deriv = _triangle_features(r, d, ids)
        # A large |derivative| makes inversion less sensitive to metric noise.
        keep = np.argsort(-np.abs(deriv), kind="stable")[:limit]
        m = len(keep)
        tri[j, :m] = features[keep]
        quad[j, :m, 0] = det[keep]
        quad[j, :m, 1] = deriv[keep]
        quad[j, :m, 2] = float(metric == "chord")
        mask[j, :m] = True
        if metric == "chord":
            estimate = _chord_fit(r[:n], d[:n, :n])
        else:
            # Linearize det C(K)=0 at K=0, then convert K to scalar S=2K.
            good = keep[np.abs(deriv[keep]) > 1.0e-7]
            estimate = np.median(-2 * det[good] / deriv[good]) if len(good) else None
        if estimate is not None and np.isfinite(estimate):
            prior[j], valid[j] = estimate, True
    return {
        key: torch.as_tensor(value[None], dtype=dtype)
        for key, value, dtype in [
            ("triangle", tri, torch.float32),
            ("quad", quad, torch.float32),
            ("motif_mask", mask, torch.bool),
            ("prior", prior, torch.float32),
            ("prior_mask", valid, torch.bool),
        ]
    }
