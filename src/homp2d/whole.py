"""End-to-end order-two GNN on a whole directed length-weighted graph."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

DEFAULT = Path(__file__).with_name("weights") / "whole" / "torus_53.pt"


def graph_tensors(neighbors, lengths):
    ids = np.asarray(neighbors)
    d = np.asarray(lengths, dtype=np.float32)
    if ids.ndim != 2 or d.shape != ids.shape or ids.dtype.kind not in "iu" or not ids.size:
        raise ValueError("Expected matching nonempty N by K neighbor and distance arrays")
    if (np.any(ids < 0) or np.any(ids >= len(ids)) or
            np.any(ids == np.arange(len(ids))[:, None]) or
            np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0) or
            not np.isfinite(d).all() or np.any(d <= 0)):
        raise ValueError("Need distinct non-self neighbors and finite positive lengths")
    return torch.tensor(ids.copy(), dtype=torch.long), torch.tensor(d.copy())


class WholeHOMP(nn.Module):
    """One scalar per vertex. Both endpoints survive the sum over intermediates."""

    def __init__(self, heads=4, width=32):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(2, 8), nn.SiLU(), nn.Linear(8, heads))
        with torch.no_grad():
            self.edge[0].weight.mul_(3)
            self.edge[2].weight.mul_(2)
        self.pair = nn.Sequential(nn.Linear(2 * heads + 1, 16), nn.SiLU(),
                                  nn.Linear(16, 16), nn.SiLU())
        self.node = nn.Sequential(nn.BatchNorm1d(16, eps=1e-7), nn.Linear(16, width),
                                  nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.readout = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 1))

    @staticmethod
    def triangles(ids, edges):
        # A_ij is zero off the graph. Read (A @ A)_ij only on observed edges.
        # Process heads individually at inference to bound peak memory.
        n, k = ids.shape
        channels = []
        for values in edges.unbind(-1):
            a = values.new_zeros((n, n)).scatter_(1, ids, values)
            paths = (a @ a).gather(1, ids)
            channels.append(paths / k)
        return torch.stack(channels, dim=-1)

    def aggregate(self, ids, lengths):
        # No node attributes, coordinates, curvature features or metric indicators.
        n, k = ids.shape
        x = lengths.new_ones(n, 1)
        scale = lengths.square().mean().sqrt()
        d = lengths / scale
        e = self.edge(torch.stack((x.expand(-1, k), d), dim=-1))
        z = self.triangles(ids, e)
        pairs = self.pair(torch.cat((e, z, d.unsqueeze(-1)), dim=-1))
        # Use the graph's length unit for the signed readout. The k/n factor
        # accounts for the fraction of a 2D sample covered by a neighborhood.
        return pairs.mean(dim=1), scale.square() * (n / k)

    def forward(self, ids, lengths):
        return self.batch([(ids, lengths)])[0]

    def batch(self, graphs):
        # Disjoint graphs share learned weights and batch statistics, never edges.
        features, scales = zip(*(self.aggregate(i, d) for i, d in graphs))
        chunks = self.node(torch.cat(features)).split([len(x) for x in features])
        result = []
        for (ids, d), h, scale in zip(graphs, chunks, scales):
            n, k = ids.shape
            a = d.new_zeros((n, n)).scatter_(1, ids, 1.0 / k)
            result.append(self.readout(torch.cat((h, a @ h), 1)).flatten() / scale)
        return result

    @torch.no_grad()
    def predict(self, neighbors, lengths, roots=None):
        if self.training:
            raise RuntimeError("Call eval() before predicting on a new graph")
        pred = self(*graph_tensors(neighbors, lengths)).numpy()
        return pred if roots is None else pred[roots]

    @classmethod
    def load(cls, path=DEFAULT):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["kind"] != "whole" or "node.0.running_mean" not in saved["state"]:
            raise ValueError("Expected a whole-graph HOMP checkpoint")
        model = cls()
        model.load_state_dict(saved["state"])
        return model.eval()
