"""Evaluation only. Both baselines estimate their own dimension."""
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree
from scipy.special import gamma

from src.models.homp import patches


def hickok(ids, lengths):
    """Hickok–Blumberg volume growth on distance-ordered graph cliques."""
    result = np.full(len(ids), np.nan)
    for i, (r, edges, q, _) in enumerate(patches(ids, lengths)):
        n = len(q)
        if n < 2:
            continue
        r, D = r[q], edges[np.ix_(q, q)]
        gram = (r[:, None]**2 + r**2 - D**2) / (2 * np.outer(r, r))
        v = np.sort(np.abs(np.linalg.eigvalsh(gram)))[::-1]
        d = 1 + np.argmax((v[:-1] - v[1:]) / (v[:-1] + .001 * v[0]))
        bw = .30 * r[-1]
        density = np.exp(-.5 * (D / bw)**2).mean(1) / (np.sqrt(2*np.pi) * bw)**d
        volume = np.cumsum(1 / density) / n
        ratio = volume * gamma(1 + d/2) / (np.pi**(d/2) * r**d)
        lo = 3*n // 4
        integral = (r**2 * (ratio-1) * np.diff(r, prepend=0))[lo:].sum()
        result[i] = -30 * (d+2) * integral / (r[-1]**5 - r[lo-1]**5)
    return result


def jones(x):
    """Jones diffusion geometry on a Euclidean cloud, 80 dimension and 50 curvature modes."""
    x = np.asarray(x, dtype=float)
    n, p = x.shape
    r, ids = cKDTree(x).query(x, 32)

    def rows(a):
        return np.asarray(a.sum(axis=1)).ravel()

    def kernel(h, factor):
        z = r**2 / (factor * h[:, None] * h[ids])
        grid = np.exp2(np.arange(-30., 10., .25))
        sums = [np.exp(-z / t).sum() for t in grid]
        slope = np.diff(np.log(sums)) / np.diff(np.log(grid))
        t = grid[slope.argmax()]
        a = csr_matrix((np.exp(-z/t).ravel(), ids.ravel(), np.arange(n+1)*32), shape=(n,n))
        return (a + a.T) * .5, t, 2 * slope.max()

    h = np.sqrt((r[:, 1:8]**2).mean(1))
    a, _, d0 = kernel(h, 2)
    h = np.sqrt(h**d0 / rows(a))
    h /= np.median(h)
    a, t, dim = kernel(h, 4)
    w = diags((rows(a) / h**dim)**(d0/4 - .5))
    a = w @ a @ w
    mass = rows(a) * h**2
    inv = diags(mass**(-.5))
    L = (diags(h**-2) - diags(1/mass) @ a) / t
    sym = (diags(h**-2) - inv @ a @ inv) / t
    vals, u = eigsh(sym, k=80, sigma=-1e-4, v0=np.random.default_rng(472).normal(size=n))
    U = inv @ u[:, vals.argsort()]

    def project(f, k):
        v = U[:, :k]
        return (v @ ((v.T * mass) @ f.reshape(n, -1))).reshape(f.shape)

    def gamma_op(a, b):
        product = a[:, :, None] * b[:, None, :]
        return .5 * ((L @ a)[:, :, None] * b[:, None, :] + a[:, :, None] * (L @ b)[:, None, :]
                     - (L @ product.reshape(n, -1)).reshape(product.shape))

    def split(k):
        y = project(x, k)
        G = gamma_op(y, y)
        w, frame = np.linalg.eigh(project(G, k))
        return y, G, w[:, ::-1], frame[:, :, ::-1]

    steps = np.column_stack([np.ones(n), split(80)[2], np.zeros(n)])
    local = (steps[:, :-1] - steps[:, 1:]).argmax(1)
    d = int(np.rint(np.median(project(local, 80))))
    if not 0 < d < p:
        print(f'Jones unavailable for estimated dimension {d} in ambient dimension {p}')
        return np.full(n, np.nan)
    y, G, w, frame = split(50)
    J = gamma_op(y, G.reshape(n, -1)).reshape(n, p, p, p) / np.median(w[:, :d].mean(1))**2
    H = .5 * (J.transpose(0, 3, 1, 2) + J.transpose(0, 3, 2, 1) - J)
    T = frame[:, :, :d]
    second = np.einsum('nabc,nal,nbi,ncj->nlij', H, frame[:, :, d:], T, T, optimize=True)
    trace = np.trace(second, axis1=2, axis2=3)
    return project((trace**2).sum(1) - (second**2).sum((1, 2, 3)), 50)
