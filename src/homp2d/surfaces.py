"""Synthetic surfaces and fixed graph draws from the 2D HOMP experiment."""

from functools import lru_cache

import numpy as np
from numpy.polynomial import legendre as leg
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

NAMES = ["uniform", "outer", "inner", "wave"]


@lru_cache(8)
def quadrature(k):
    z, w = leg.leggauss(k)
    loc = (z + 1) / 2
    basis = leg.legvander(z, k - 1)
    inv = basis.T * ((2 * np.arange(k) + 1) / 2)[:, None] * w[None, :]
    B = leg.legint(np.eye(k), 2, lbnd=-1, axis=0) / 4
    V = leg.legvander(z, k + 1)
    U = V @ B
    M = (U - loc[:, None] * B.sum(0)) @ inv
    return loc, w / 2, M.T


def design(rng, n, name, R=2.0):
    total = 0
    vals = []
    rho = []
    while total < n:
        u, v = rng.uniform(-np.pi, np.pi, size=(2, 3 * n))
        if name == "uniform":
            wt = np.ones(len(u))
        elif name == "wave":
            wt = 1 + 0.80 * np.sin(3 * u + 2 * v)
        else:
            beta = 0.80 if name == "outer" else -0.8
            wt = (1 + beta * np.cos(u)) / (1 + beta / (2 * R))
        sel = rng.random(len(u)) * 6.8 < (R + np.cos(u)) * wt
        vals.append(np.c_[u[sel], v[sel]])
        rho.append(wt[sel] / (4 * np.pi**2 * R))
        total += sel.sum()
    return np.vstack(vals)[:n], np.concatenate(rho)[:n]


def points(t, R=2.0):
    u, v = t.T
    rad = R + np.cos(u)
    return np.c_[rad * np.cos(v), rad * np.sin(v), np.sin(u)]


def ellipsoid(rng, n):
    axes = np.array([1.6, 1.25, 1.0])
    # area correction for the linear map from the sphere
    accepted = []
    while sum(map(len, accepted)) < n:
        v = rng.normal(size=(2 * n, 3))
        v = v / np.linalg.norm(v, axis=1)[:, None]
        prob = axes.min() * np.linalg.norm(v / axes, axis=1)
        accepted.append(v[rng.random(len(v)) < prob])
    u = np.vstack(accepted)[:n]
    return u * axes, 2 / (axes.prod() ** 2 * np.linalg.norm(u / axes, axis=1) ** 4)


def cylinder(rng, n, query):
    theta = rng.uniform(-np.pi, np.pi, n)
    z = rng.uniform(-1, 1, n) * (1 if query else 3)
    return np.c_[np.cos(theta), np.sin(theta), z], np.zeros(n)


def torus(rng, n):
    R, r = 2.4, 0.9
    accept = []
    while sum(map(len, accept)) < n:
        u, v = rng.uniform(-np.pi, np.pi, (2, 2 * n))
        choose = rng.random(len(u)) * (R + r) < R + r * np.cos(u)
        accept.append(np.c_[u[choose], v[choose]])
    u, v = np.vstack(accept)[:n].T
    a = R + r * np.cos(u)
    return np.c_[a * np.cos(v), a * np.sin(v), r * np.sin(u)], 2 * np.cos(u) / (r * a)


def length(a, b, R, A, ring, k=6):
    du, dv = (b - a).T
    if ring:
        du = (du + np.pi) % (2 * np.pi) - np.pi
    dv = (dv + np.pi) % (2 * np.pi) - np.pi
    t, w, M = quadrature(k)
    line = a[:, 0, None] + du[:, None] * t
    u = line
    for it in range(80):
        rad = R + A * np.cos(u)
        p = dv / ((1 / rad**2) @ w)
        acc = -A * np.sin(u) * p[:, None] ** 2 / rad**3
        nxt = line + acc @ M
        if abs(nxt - u).max() < 5.0e-13:
            break
        u = nxt
    else:
        if len(u) > 1:
            mid = len(u) // 2
            return np.r_[
                length(a[:mid], b[:mid], R, A, ring, k),
                length(a[mid:], b[mid:], R, A, ring, k),
            ]
        from scipy.optimize import root

        def fun(v):
            rad = R + A * np.cos(v)
            mom = dv / ((1 / rad**2) @ w)
            return v - line[0] - (-A * np.sin(v) * mom**2 / rad**3) @ M

        u = root(fun, line[0], tol=1e-12).x.reshape(1, -1)
        assert np.max(abs(fun(u[0]))) < 1e-9
        rad = R + A * np.cos(u)
        p = dv / ((1 / rad**2) @ w)
        acc = -A * np.sin(u) * p[:, None] ** 2 / rad**3
    return np.hypot(du - acc @ ((1 - t) * w), p / (R + A * np.cos(a[:, 0])))


def graph(x, k=256):
    d, i = cKDTree(x).query(x, k=k + 1)
    return i[:, 1:].astype("i"), d[:, 1:]


def geograph(uv, x, r, R, A, ring, k=256):
    # Sorted chords are a lower bound for geodesics. Enlarge only rows with uncertified radii.
    ids, lower = graph(x, k + 1)
    n = len(x)
    keys = ids[:, :k].astype("int64")
    row = np.arange(n)[:, None]
    keys, inv = np.unique(
        np.minimum(keys, row) * n + np.maximum(keys, row), return_inverse=True
    )
    lengths = (
        np.concatenate(
            [
                length(uv[z // n], uv[z % n], R, A, ring)
                for z in np.array_split(keys, 1 + len(keys) // 16384)
            ]
        )
        * r
    )
    dd = lengths[inv.reshape(n, k)]
    assert (dd >= lower[:, :k] - 1e-6).all()
    cand = ids[:, :k].copy()
    remaining = np.where(dd.max(1) > lower[:, k] + 1.0e-12)[0]
    tree = cKDTree(x)
    if len(remaining):
        radii = dd[remaining].max(1)
        extra = tree.query_ball_point(x[remaining], radii)
        rows = []
        js = []
        for i, group in zip(remaining, extra):
            newer = list(set(group).difference(cand[i]).difference([i]))
            if newer:
                rows.extend([i] * len(newer))
                js.extend(newer)
        rows = np.asarray(rows, int)
        js = np.asarray(js, int)
        if len(rows) > 0:
            off = np.searchsorted(rows, np.arange(n + 1))
            extra_d = (
                np.concatenate(
                    [
                        length(
                            uv[np.minimum(rows[idx], js[idx])],
                            uv[np.maximum(rows[idx], js[idx])],
                            R,
                            A,
                            ring,
                        )
                        for idx in np.array_split(
                            np.arange(len(rows)), 1 + len(rows) // 8192
                        )
                    ]
                )
                * r
            )
            for i in remaining:
                a, b = off[i : i + 2]
                if a == b:
                    continue
                all_d = np.concatenate([dd[i], extra_d[a:b]])
                order = np.argpartition(all_d, k - 1)[:k]
                dd[i] = all_d[order]
                cand[i] = np.concatenate([cand[i], js[a:b]])[order]
    order = dd.argsort(1)
    return cand[row, order], dd[row, order]


def undirected_noise(ids, d, rng, sd):
    # Preserve prior random errors on the 32-NN subgraph and share all remaining errors across k.
    n = len(ids)
    r = np.arange(n)[:, None]
    key = np.minimum(r, ids) * n + np.maximum(r, ids)
    unique, inv = np.unique(key, return_inverse=True)
    prev = np.searchsorted(unique, np.unique(key[:, :32]))
    sel = np.ones(len(unique), bool)
    sel[prev] = False
    z = np.empty(len(unique))
    z[prev] = rng.normal(size=len(prev))
    z[sel] = rng.normal(size=sel.sum())
    return d * (1 + sd * z[inv.reshape(d.shape)])


def train_case(j, save):
    # Open surfaces of revolution with meridian arc length u, independent of every ring torus used at test.
    rng = np.random.default_rng([821913, j])
    n = 4608
    R = rng.uniform(1.72, 2.46)
    A = rng.uniform(0.6, 0.955)
    r = rng.uniform(0.62, 1.22)
    phase = rng.uniform(-np.pi, np.pi)
    u, v = rng.uniform(-np.pi, np.pi, (2, 6 * n))
    u *= 1.35
    factor = [
        np.ones_like(u),
        1 + 0.52 * np.sin(1.4 * u + phase),
        1 + 0.5 * np.cos(v + phase),
        1 + 0.48 * np.sin(1.8 * u + v + phase),
    ][j % 4]
    keep = rng.uniform(0, 6, len(u)) < (R + A * np.cos(u)) * factor
    uv = np.c_[u[keep], v[keep]][:n]
    assert len(uv) == n
    u, v = uv.T
    grid = np.linspace(-5, 5, 6001)
    height = CubicSpline(
        grid,
        cumulative_trapezoid(np.sqrt(1 - A * A * np.sin(grid) ** 2), grid, initial=0),
    )
    rad = R + A * np.cos(u)
    x = r * np.c_[rad * np.cos(v), rad * np.sin(v), height(u)]
    y = 2 * A * np.cos(u) / (r * r * rad)
    sel = np.flatnonzero(abs(u) < 2.94)
    prefix = f"tr{j}_"
    save(prefix + "C", *graph(x), y, sel)
    ii, dd = geograph(uv, x, r, R, A, False)
    save(prefix + "G", ii, dd, y, sel)
    z = rng.normal(size=x.shape)
    sigma = [0.0005, 0.002, 0.005, 0.01, 0.02, 0.03][(j // 2 + j) % 6]
    sd = sigma * (1 + 0.5 * np.sin(u - 2 * v + phase)) if j % 2 else sigma * np.ones(n)
    save(prefix + "X", *graph(x + sd[:, None] * z), y, sel)
    relative = [0.00003, 0.0001, 0.0005, 0.001, 0.003, 0.01][(j // 3 + j) % 6]
    save(prefix + "D", ii, undirected_noise(ii, dd, rng, relative), y, sel)


def test_case(j, save):
    rep, c = divmod(j, 3)
    p = design(np.random.default_rng([19063, 1, rep, c + 1]), 8192, NAMES[c + 1])[0]
    q = design(np.random.default_rng([38192, 1, rep]), 24, "uniform")[0]
    uv = np.vstack([q, p])
    x = points(uv)
    y = 2 * np.cos(uv[:, 0]) / (2 + np.cos(uv[:, 0]))
    sel = np.arange(24)
    prefix = f"te{j}_"
    save(prefix + "C", *graph(x), y, sel)
    z = np.random.default_rng([51946, rep, c + 1]).standard_normal((8192, 3))
    save(prefix + "X", *graph(np.vstack((x[:24], x[24:] + 0.02 * z))), y, sel)
    ii, dd = geograph(uv, x, 1, 2, 1, True)
    save(prefix + "G", ii, dd, y, sel)
    save(
        prefix + "D",
        ii,
        undirected_noise(ii, dd, np.random.default_rng([8417, j]), 0.001),
        y,
        sel,
    )


SHAPES = [
    ("torus2", torus, 8192),
    ("ellipsoid", ellipsoid, 2100),
    ("cylinder", cylinder, 3900),
]


def field_case(j, save):
    i, idx = divmod(j, 3)
    name, fn, n = SHAPES[idx]
    rng = np.random.default_rng([549103, i, idx])
    x, _ = fn(rng, n, False) if name == "cylinder" else fn(rng, n)
    q, y = fn(rng, 24, True) if name == "cylinder" else fn(rng, 24)
    b = rng.normal(size=3)
    b /= np.linalg.norm(b)
    sd = 0.020 + 0.015 * np.sin(2.2 * x @ b + rng.uniform(-np.pi, np.pi))
    X = x + sd[:, None] * rng.normal(size=x.shape)
    save(f"field{j}", *graph(np.vstack([q, X])), y, np.arange(24))


def sample(j):
    rng = np.random.default_rng([5938571, j])
    nt = 128 if j < 80 else 12
    n = 4096 + nt
    if j % 2:
        # Height graph from a random sum of wave modes.
        q = rng.uniform(-1.75, 1.75, (nt, 2))
        z = rng.uniform(-1, 1, (4096, 2))
        z += rng.uniform(-0.14, 0.14, (1, 2)) * np.sin(np.pi * z * 2)
        uv = np.vstack([q, z * 2.95])
        b = rng.uniform(0.35, 2.75, (6, 1))
        ang = rng.uniform(-np.pi, np.pi, (6, 1))
        w = b * np.column_stack([np.cos(ang), np.sin(ang)])
        amp = rng.normal(0, rng.uniform(0.04, 0.62), 6) / b[:, 0] ** 2
        f = uv @ w.T + rng.uniform(0, 2 * np.pi, 6)
        x = np.column_stack([uv, np.cos(f) @ amp])
        grad = -(np.sin(f[:nt]) * amp) @ w
        hess = -np.einsum("ai,ib,ic->abc", np.cos(f[:nt]) * amp, w, w)
        y = 2 * np.linalg.det(hess) / (1 + (grad**2).sum(1)) ** 2
    else:
        # Surface of revolution with an elliptic cross-section.
        a = rng.uniform(0.65, 1.18)
        b = a * rng.uniform(0.82, 1.27)
        R = rng.uniform(1.8, 3.15) * a
        u, v = rng.uniform(-np.pi, np.pi, (2, n))
        u += rng.uniform(-0.78, 0.78) * np.sin(u)
        rad = R + a * np.cos(u)
        x = np.column_stack([rad * np.cos(v), rad * np.sin(v), b * np.sin(u)])
        y = (
            2
            * a
            * b
            * b
            * np.cos(u)
            / rad
            / (a * a * np.sin(u) ** 2 + b * b * np.cos(u) ** 2) ** 2
        )[:nt]
    sd = 0 if j % 6 < 2 else rng.uniform(0.003, 0.033)
    sig = sd * (
        1 + rng.uniform(0.0, 0.65) * np.sin(2 * x[:, 1] + rng.uniform(-np.pi, np.pi))
    )
    sig[:nt] = 0
    ids, d = graph(x + sig[:, None] * rng.normal(size=x.shape))
    return ids, d, y
