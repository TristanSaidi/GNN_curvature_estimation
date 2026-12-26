"""Frozen graph encoding and shared spectral filters for scalar curvature."""
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from torch import nn


def patches(ids, lengths, roots=None):
    """Rooted stars and greedy cliques using only observed edges in either direction."""
    adj = csr_matrix((lengths.ravel(), ids.ravel(), np.arange(len(ids)+1)*256),
                     shape=(len(ids), len(ids)))
    adj = adj.maximum(adj.T)
    for node in (range(len(ids)) if roots is None else roots):
        nbr, r = ids[node], lengths[node]
        edges = adj[nbr][:, nbr].toarray()
        keep = np.ones(256, dtype=bool)
        for i in range(256):
            if keep[i]:
                keep[i+1:] &= edges[i, i+1:] > 0
        yield r, edges, np.flatnonzero(keep), nbr


def channels(r, edges, clique, nbr, lengths):
    # Length ratios, triangle moments and degrees in the nearest 16, 64 and 128 stars.
    ranks = [0, 1, 3, 7, 15, 31, 95, 127, 191, 255]
    stats = [r[63]**2, *np.log(r[ranks] / r[63])]
    for k in (16, 64, 128):
        block = edges[:k, :k]
        i, j = np.nonzero(np.tril(block, -1))
        t = block[i, j]
        c = (r[i]**2 + r[j]**2 - t**2) / (2*r[i]*r[j])
        degree = (block > 0).sum(1) / (k-1)
        stats.extend([degree.mean(), *(v.sum() / max(1, len(t)) for v in
                      (c, c**2, c**3, c**4, t/r[63], t**2/r[63]**2, c < 0)), degree.var(),
                      ((degree - degree.mean())**3).mean(),
                      np.log(lengths[nbr[:k], 63] / r[63]).mean(),
                      np.log(lengths[nbr[:k], k-1] / r[k-1]).mean()])

    # Match the training cache's float32 patch distances before polarization.
    q = clique[:72]
    m = len(q)
    a = r[q].astype('f').astype(float)**2
    D = edges[np.ix_(q, q)].astype('f').astype(float)
    B = (a[:, None] + a - D**2) / (2*a.sum())
    w, U = np.linalg.eigh(B)
    w, U = w[::-1], U[:, ::-1]
    J = U.sum(0)**2 / m
    V = ((a / a.sum() * m) @ U)**2 / m
    A = (U * ((B * B) @ U)).sum(0) * m
    stats.extend([np.log(len(clique)), np.log(a.mean() / np.float32(stats[0])),
                  w @ w, (w**3).sum(), w @ J, w @ V, w @ A,
                  w**2 @ A, w**2 @ V, w**2 @ J])
    # Each rank gets its eigenvalue and three contractions of the remaining modes.
    tails = np.cumsum((w * np.stack([J, V, A]))[:, ::-1], axis=1)[:, ::-1]
    modes = np.pad(np.arcsinh(1e6 * np.vstack([w, tails])), ((0, 0), (0, 72-m)))
    return np.concatenate([stats, modes.ravel()])


def encode(ids, lengths):
    """N x 256 outgoing neighbor indices and corresponding unsquared lengths."""
    ids, lengths = np.asarray(ids), np.asarray(lengths, dtype=float)
    if (ids.shape != (len(ids), 256) or lengths.shape != ids.shape or ids.dtype.kind not in 'iu'
            or np.any((ids < 0) | (ids >= len(ids))) or (ids == np.arange(len(ids))[:, None]).any()
            or (np.diff(np.sort(ids, axis=1)) == 0).any()
            or not np.isfinite(lengths).all() or (lengths <= 0).any()):
        raise ValueError('Expected 256 distinct non-self neighbors per node with positive lengths')
    order = lengths.argsort(1)
    ids = np.take_along_axis(ids, order, 1)
    lengths = np.take_along_axis(lengths, order, 1)
    with threadpool_limits(limits=1, user_api='blas'):
        z = np.array([channels(*patch, lengths) for patch in patches(ids, lengths)], dtype='f')
    # The root and its eight nearest neighbors share one graph encoding.
    adj = z[ids[:, :8]]
    rel = np.log(adj[:, :, 0] / z[:, :1])
    dist = lengths[:, :8].astype('f') / np.sqrt(z[:, :1])
    x = np.column_stack([z[:, 1:], adj[:, :, 1:].mean(1), adj[:, :, 1:].std(1),
                         rel.mean(1), rel.std(1), dist.mean(1), dist.std(1)])
    scale = z[:, 0] * np.exp(2 * z[:, 10])  # squared radius to neighbor 256
    return torch.from_numpy(x), torch.from_numpy(scale)


class HOMP(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('center', torch.zeros(1036))
        self.register_buffer('spread', torch.ones(1036))
        self.register_buffer('grid', torch.zeros(72))
        self.filters = nn.Sequential(nn.Linear(14, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU())
        self.summary = nn.Sequential(nn.Linear(172, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU())
        self.combine = nn.Sequential(nn.Linear(100, 96), nn.SiLU(), nn.Linear(96, 48),
                                     nn.SiLU(), nn.Linear(48, 2))
        state = torch.load(Path(__file__).with_suffix('.pt'), weights_only=True, map_location='cpu')
        self.load_state_dict(state['model'])

    def forward(self, x, scale):
        v = ((x - self.center) / self.spread).clamp(-6, 6)
        features = torch.cat([v[:, :56], v[:, 344:400], v[:, 688:744], v[:, -4:]], 1)
        local = x[:, 56:344].reshape(-1, 4, 72) / 10
        mean = x[:, 400:688].reshape(-1, 4, 72) / 10
        grid = self.grid.expand(len(x), 1, -1)
        lag = torch.cat([local[:, :, :1], local[:, :, :-1]], 2)
        ranks = torch.cat([lag, local, mean, grid, grid - x[:, 47:48, None] / 4], 1)
        h = self.filters(ranks.transpose(1, 2).contiguous())
        moments = [h.sum(1) / 3, h.amax(1), (h * grid.transpose(1, 2)).sum(1) / 3]
        raw = self.combine(torch.cat([self.summary(features), *moments], 1))
        return raw[:, 0] / scale, (raw[:, 1] + 2.7).exp()
