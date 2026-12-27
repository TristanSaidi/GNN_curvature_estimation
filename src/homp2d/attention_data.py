"""Non-toroidal training and selection graphs for the attention comparison."""

import numpy as np
import torch

from .surfaces import graph
from .train_whole import sample
from .whole import graph_tensors

FAMILIES = ("quadratic", "wave", "sphere", "disk", "deformed", "deformed")
DEGREES = {"fit": (40, 64, 96, 256, 64, 40), "selection": (64, 40, 256, 96)}


def radial_surface(p, radius, w, a, phase):
    """Sample geometry and analytic supervision. Only edge IDs and lengths reach the GNN."""
    f = p @ w.T + phase
    c = np.cos(f) * a
    r = 1 + c.sum(axis=1)
    g = -(np.sin(f) * a) @ w
    radial = (g * p).sum(1)
    g -= radial[:, None] * p
    jac = r * np.sqrt(r**2 + (g*g).sum(1))

    # First and second fundamental forms of the radial parameterization,
    # used ONLY for the target. Columns of t are a tangent basis on the unit sphere.
    axis = np.eye(3)[np.argmin(abs(p), axis=1)]
    u = np.cross(p, axis)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    t = np.stack([u, np.cross(p, u)], axis=2)
    dr = (g[:, :, None] * t).sum(axis=1)
    wt = w @ t
    hess = -(wt.transpose(0, 2, 1) @ (wt * c[:, :, None]))
    hess -= (radial + r)[:, None, None] * np.eye(2)
    second = r[:, None, None] * hess - 2 * dr[:, :, None] * dr[:, None, :]
    second /= (jac / r)[:, None, None]
    y = 2 * np.linalg.det(second) / (radius * jac)**2
    return (radius * r)[:, None] * p, jac, y


def deformed(split, index, n, degree):
    """Positive radial functions on S^2. Every draw has genus zero."""
    rng = np.random.default_rng([62719, ("fit", "selection").index(split), index])
    radius = rng.uniform(1.45, 2.6)
    w = rng.normal(size=(5, 3))
    w *= rng.uniform(2.5, 5.6, (5, 1)) / np.linalg.norm(w, axis=1, keepdims=True)
    a = rng.uniform(.24, .45) * rng.dirichlet(np.full(5, 2.))
    phase = rng.uniform(-np.pi, np.pi, len(a))
    # Rejection sampling proportional to area, with a valid bound on the Jacobian.
    rmax = 1 + a.sum()
    gmax = a @ np.linalg.norm(w, axis=1)
    bound = rmax * np.hypot(rmax, gmax)
    points, labels = [], []
    left = n
    while left:
        p = rng.standard_normal((max(64, 4 * left), 3))
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        xyz, jac, y = radial_surface(p, radius, w, a, phase)
        keep = np.flatnonzero(rng.random(len(p)) * bound < jac)[:left]
        points.append(xyz[keep])
        labels.append(y[keep])
        left -= len(keep)
    xyz = np.concatenate(points)
    if index % 3 == 1:
        xyz += rng.uniform(.002, .025) * rng.normal(size=xyz.shape)
    return *graph(xyz, degree), np.concatenate(labels)


def make_graphs(split):
    """One group per batch slot. Use disjoint seeds in all groups and splits."""
    count = 12 if split == "fit" else 4
    degrees = DEGREES[split]
    groups = []
    for slot, family in enumerate(FAMILIES):
        group = []
        for i in range(count):
            degree = degrees[i % len(degrees)]
            if family == "deformed":
                # Interleave both groups so noise and resolution vary independently.
                j = 2*i + slot - 4
                ids, lengths, truth = deformed(split, j, 1024, degree)
            else:
                ids, lengths, truth = sample(family, split, i, 1024, degree)
            group.append((*graph_tensors(ids, lengths), torch.tensor(truth, dtype=torch.float32)))
        groups.append(group)
    return groups
