"""Selected graph-only surface model from HOMP-connectivity (rich + wide)."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.models.homp import patches

WEIGHTS = Path(__file__).with_name("weights")
SELECTED = WEIGHTS / "selected.pt"


def dot(X, Y):
    return (X * Y).sum((-1, -2))


def trace(X):
    return X.diagonal(dim1=-2, dim2=-1).sum(-1)


def rich(d):
    r = d[:, 0, 1:].square()
    m = (r > 0).double()
    n = m.sum(1)
    h2 = 2 * r.sum(1) / n
    B = (
        (r[:, :, None] + r[:, None, :] - d[:, 1:, 1:].square())
        * m[:, None, :]
        * m[:, :, None]
        / ((2 * h2 * n)[:, None, None])
    )
    w, F = torch.linalg.eigh(B)
    U = F[:, :, -2:]
    L = w[:, -2:].clamp_min(0.0)
    R = B - (U * L[:, None, :]) @ U.transpose(1, 2)
    a, b = (U * (L * n[:, None]).sqrt()[:, None, :]).unbind(2)
    # Factors for the entrywise powers 2,3,4 of the two-mode pair matrix.
    denom = n.sqrt()[:, None, None]
    Z = torch.stack([a * a, b * b, 2**0.5 * a * b], 2) / denom
    Y = torch.stack([a**3, b**3, 3**0.5 * a * a * b, 3**0.5 * a * b * b], 2) / denom
    W = (
        torch.stack([a**4, b**4, 2 * a**3 * b, 2 * a * b**3, 6**0.5 * a * a * b * b], 2)
        / denom
    )

    def proj(G):
        return G - U @ (U.transpose(1, 2) @ G)

    V = proj(m[:, :, None] / denom)
    Y = proj(Y)
    W = proj(W)
    Z = proj(Z)
    norm = dot(R, R).sqrt().clamp_min(1e-14)
    states = []
    ctx = [
        torch.log(n / 64),
        dot(B, B),
        L[:, 0],
        L[:, 1],
        trace(R) / norm,
        w[:, -3] / norm,
        w[:, 0] / norm,
        norm.log(),
    ]
    # Regularize through the higher-degree pair kernels, then mix and pool.
    for G in (
        None,
        V,
        Y,
        torch.cat([V, Y], 2),
        torch.cat([Y, W], 2),
        torch.cat([V, Y, W], 2),
    ):
        Zp = Z
        if G is not None:
            C = G.transpose(1, 2) @ G
            Zp = Z - G @ torch.linalg.solve(
                C + torch.eye(G.size(2)) * 1.0e-6, G.transpose(1, 2) @ Z
            )
        T = Zp.transpose(1, 2) @ Z
        J = torch.linalg.inv(T + torch.eye(3) * 3.0e-6)
        A = Zp @ J
        P = R @ A
        S = A.transpose(1, 2) @ P
        a2, b2 = trace(S), S[:, :2, :2].sum((1, 2))
        states.extend([a2, b2])
        ctx.extend(
            [
                trace(J).clamp_min(1e-10).log(),
                dot(A, A).clamp_min(1e-10).log(),
                dot(P, P).clamp_min(1e-20).log(),
                dot(S, S).clamp_min(1e-20).log(),
            ]
        )
    raw = torch.stack(states, 1)
    scale = raw.square().mean(1, keepdim=True).clamp_min(1.0e-18).sqrt()
    return torch.cat(
        [h2[:, None], raw, torch.stack(ctx, 1), raw / scale, scale.log()], 1
    ).float()


class Rich(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(45))
        self.register_buffer("spread", torch.ones(45))
        self.gates = nn.Sequential(
            nn.Linear(45, 192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.SiLU(),
            nn.Linear(128, 96),
            nn.SiLU(),
            nn.Linear(96, 32),
        )
        self.bank = nn.Parameter(torch.randn(32, 12) * 0.08)
        self.skip = nn.Parameter(torch.zeros(12))

    def compiled(self, x):
        coefficients = (
            self.gates(((x[:, 13:] - self.mean) / self.spread).clamp(-6, 6)) @ self.bank
            + self.skip
        )
        return (x[:, 1:13].clamp(-1, 1) * coefficients).sum(-1) / x[:, 0]

    def forward(self, d):
        return self.compiled(rich(d.double()))


class Multiscale(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(24))
        self.register_buffer("sd", torch.ones(24))
        self.mlp = nn.Sequential(
            nn.Linear(24, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 11),
        )

    def forward(self, b, x):
        w = self.mlp(((x - self.mu) / self.sd).clamp(-5, 5)).softmax(1)
        return (b * w).sum(1)


def summarize(p, x, d):
    # All context comes from the pair states, graph lengths and frozen local predictions.
    h = x[:, 0, 0]
    y = h[:, None] * p
    c = x[:, 0]
    features = [c[:, j] for j in [13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24]]
    features += [x[:, :, j].median(1).values for j in [17, 20, 23, 24]]
    features.extend([(d[:, -1] ** 2 / h).log(), (d[:, 7] ** 2 / h).log()])
    means = [p[:, 0]]
    for w in [5, 9, 17, 33, 65]:
        v = y[:, :w]
        m = v.median(1, keepdim=True).values
        s = (v - m).abs().median(1, keepdim=True).values.clamp_min(1.0e-9)
        f = (1 + ((v - m) / (3 * s)) ** 2).reciprocal()
        means.extend([p[:, :w].mean(1), (p[:, :w] * f).sum(1) / f.sum(1)])
        features.append(s[:, 0].log())
    features.extend(
        [
            y.std(1).clamp_min(1e-10).log(),
            (y - y[:, :1]).abs().mean(1).clamp_min(1.0e-10).log(),
        ]
    )
    return torch.stack(means, 1), torch.stack(features, 1)


def encode(neighbors, lengths, roots=None, *, smooth=True):
    """Return the 58 patch features and distances needed for each requested root."""
    ids = np.asarray(neighbors)
    d = np.asarray(lengths, dtype=np.float64)
    if ids.ndim != 2 or ids.shape != d.shape or ids.shape[1] != 256 or ids.dtype.kind not in "iu":
        raise ValueError("Expected N by 256 integer neighbor IDs and corresponding lengths")
    if (np.any(ids >= len(ids)) or np.any(ids < 0) or not np.isfinite(d).all()
            or np.any(d <= 0) or np.any(ids == np.arange(len(ids))[:, None])
            or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)):
        raise ValueError("Expected distinct, non-self neighbors and finite positive lengths")
    roots = np.arange(len(ids)) if roots is None else np.asarray(roots)
    if (roots.ndim != 1 or roots.dtype.kind not in "iu" or not roots.size
            or np.any(roots < 0) or np.any(roots >= len(ids))):
        raise ValueError("Invalid query indices")

    order = d.argsort(axis=1)
    ids = np.take_along_axis(ids, order, axis=1)
    d = np.take_along_axis(d, order, axis=1)
    k = 64 if smooth else 0
    nodes = np.column_stack((roots, ids[roots, :k]))
    unique, inverse = np.unique(nodes, return_inverse=True)
    features = torch.empty(len(unique), 58)
    groups = {}

    def flush(group):
        # Reproduce the archive's float32 distance cache and float64 eigensolver.
        size = max(len(matrix) for _, matrix in group)
        batch = np.zeros((len(group), size, size), dtype=np.float64)
        for i, (_, matrix) in enumerate(group):
            batch[i, :len(matrix), :len(matrix)] = matrix
        features[[i for i, _ in group]] = rich(torch.from_numpy(batch))
        group.clear()

    # The same greedy clique as the original C++ extractor, without a build step.
    for i, (r, edges, q, _) in enumerate(patches(ids, d, unique)):
        if len(q) < 3:
            raise ValueError("Need at least three connected neighbors per patch")
        matrix = np.zeros((len(q) + 1, len(q) + 1), dtype=np.float32)
        matrix[0, 1:] = matrix[1:, 0] = r[q]
        matrix[1:, 1:] = edges[np.ix_(q, q)]
        group = groups.setdefault((len(q) + 7) // 8, [])
        group.append((i, matrix))
        if len(group) == 32:
            flush(group)
    for group in groups.values():
        if group:
            flush(group)
    return features[inverse.reshape(nodes.shape)], torch.as_tensor(d[roots, :k], dtype=torch.float32)


class SurfaceHOMP(nn.Module):
    """Local curvature predictor followed by learned smoothing over 4–64 neighbors."""

    def __init__(self, checkpoint=SELECTED):
        super().__init__()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["kind"] != "wide" or state["k"] != 256:
            raise ValueError("Expected a 256-neighbor wide checkpoint")
        self.seed = state["seed"]
        self.local = Rich()
        self.local.load_state_dict(state["state"])
        self.smoother = Multiscale()
        self.smoother.load_state_dict(state["average"])
        self.eval()

    def forward(self, x, distances):
        p = torch.cat([self.local.compiled(z) for z in x.flatten(0, 1).split(4096)])
        return self.smoother(*summarize(p.view(len(x), -1), x, distances))

    @torch.no_grad()
    def predict(self, neighbors, lengths, roots=None):
        return self(*encode(neighbors, lengths, roots)).numpy()
