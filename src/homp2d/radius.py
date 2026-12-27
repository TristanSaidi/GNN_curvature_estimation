"""Single and multiscale HOMP on complete, variable-degree radius neighborhoods."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from .whole import WholeHOMP

RADII = {"single": (1.1,), "multi": (0.55, 0.825, 1.1)}
WEIGHTS = Path(__file__).with_name("weights") / "radius"


class Edges(NamedTuple):
    src: torch.Tensor
    dst: torch.Tensor
    degree: torch.Tensor
    lengths: torch.Tensor


def check_radii(radii):
    values = tuple(float(r) for r in radii)
    if (not values or not np.isfinite(values).all() or values[0] <= 0
            or any(a >= b for a, b in zip(values, values[1:]))):
        raise ValueError("Radii must be finite, positive and strictly increasing")
    return values


def neighborhoods(ids, distances, radii):
    """Filter complete distance rows, or lists that cover the largest radius.

    Rows may include self. Never truncate to the first k edges before filtering.
    """
    radii = check_radii(radii)
    ids, distances = np.asarray(ids), np.asarray(distances)
    if (ids.ndim != 2 or ids.shape != distances.shape or ids.dtype.kind not in "iu"
            or np.any(ids < 0) or np.any(ids >= len(ids))
            or not np.isfinite(distances).all() or np.any(distances < 0)):
        raise ValueError("Invalid neighbor IDs or distances")
    src, pos = np.nonzero(distances <= radii[-1])
    dst = ids[src, pos]
    keep = src != dst
    d = distances[src, pos][keep]
    src, dst = src[keep], dst[keep].astype(np.int64)
    if not len(d) or np.any(d <= 0):
        raise ValueError("Need at least one edge and positive non-self lengths")
    if len(np.unique(src * len(ids) + dst)) != len(src):
        raise ValueError("Duplicate edges")
    levels = []
    for r in radii:
        mask = d <= r
        i = src[mask]
        deg = np.bincount(i, minlength=len(ids))
        levels.append(Edges(torch.from_numpy(i), torch.from_numpy(dst[mask]),
                            torch.from_numpy(deg), torch.tensor(d[mask], dtype=torch.float32)))
    return tuple(levels)


class RadiusHOMP(nn.Module):
    """Shared order-two messages, with one learnable gain per inner scale and channel."""

    def __init__(self, radii=RADII["multi"]):
        super().__init__()
        self.radii = check_radii(radii)
        base = WholeHOMP()
        self.edge, self.pair = base.edge, base.pair
        self.node, self.readout = base.node, base.readout
        # At initialization the outer graph alone produces the single-radius model.
        if len(self.radii) > 1:
            self.gains = nn.Parameter(torch.zeros(len(self.radii) - 1, 16))

    def messages(self, edges):
        i, j, degree, lengths = edges
        n = len(degree)
        if not len(i):
            return lengths.new_zeros(n, 16)
        d = lengths / lengths.square().mean().sqrt()
        e = self.edge(torch.stack((torch.ones_like(d), d), dim=-1))
        # A separate A @ A per level keeps both legs of each path inside its radius.
        loc = i * n + j
        parts = []
        for v in e.unbind(-1):
            a = v.new_zeros(n*n).scatter_(0, loc, v).view(n, n)
            parts.append((a @ a).flatten().index_select(0, loc))
        z = torch.stack(parts, dim=-1) / degree.index_select(0, i)[:, None]
        pairs = self.pair(torch.cat((e, z, d[:, None]), dim=-1))
        # Rows are contiguous. An isolated node receives an all-zero pooled message.
        pool = torch.segment_reduce(pairs, "sum", lengths=degree)
        return pool / degree.clamp_min(1)[:, None]

    def fuse(self, levels):
        if len(levels) != len(self.radii):
            raise ValueError("Need one graph per radius")
        pooled = self.messages(levels[-1])
        for s, edges in enumerate(levels[:-1]):
            pooled = pooled + self.gains[s] * self.messages(edges)
        return pooled

    def batch(self, graphs):
        features = [self.fuse(levels) for levels in graphs]
        nodes = self.node(torch.cat(features)).split([len(x) for x in features])
        outputs = []
        for levels, h in zip(graphs, nodes):
            i, j, degree, lengths = levels[-1]
            # Same neighbor readout and dimensional scaling as the single-radius pilot.
            n = len(h)
            a = h.new_zeros(n, n)
            a[i, j] = 1. / degree.index_select(0, i)
            scale = lengths.square().mean() * (n*n / len(i))
            outputs.append(self.readout(torch.cat((h, a @ h), 1)).flatten() / scale)
        return outputs

    def forward(self, levels):
        return self.batch([levels])[0]

    @torch.no_grad()
    def predict(self, ids, distances):
        if self.training:
            raise RuntimeError("Call eval() before predicting")
        return self(neighborhoods(ids, distances, self.radii)).numpy()

    @classmethod
    def load(cls, path):
        item = torch.load(path, map_location="cpu", weights_only=True)
        if item["experiment"] != "radius_v1":
            raise ValueError("Wrong experiment")
        net = cls(item["radii"])
        net.load_state_dict(item["state"])
        return net.eval()
