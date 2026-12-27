"""Edge-aware attention, optionally preceded by learned order-two messages."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .whole import graph_tensors


class ResidualAttention(nn.Module):
    """Two attention heads. A node can retain its own state via the residual."""

    def __init__(self, width=32, heads=2, channels=4):
        super().__init__()
        self.heads, self.channels = heads, channels
        self.score = nn.Linear(width, heads * 2)
        self.value = nn.Linear(width, heads * channels)
        self.update = nn.Sequential(nn.Linear(width + heads * channels, width),
                                    nn.SiLU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, h, ids, bias):
        n, k = ids.shape
        src, dst = self.score(h).chunk(2, dim=-1)
        logits = src[:, None, :] + dst.index_select(0, ids.flatten()).view(n, k, -1) + bias
        weights = F.leaky_relu(logits, 0.2).softmax(dim=1)
        values = self.value(h).index_select(0, ids.flatten()).view(n, k, self.heads, self.channels)
        msg = (weights[..., None] * values).sum(1).flatten(1)
        return self.norm(h + self.update(torch.cat((h, msg), 1)))


class GraphAttention(nn.Module):
    """One end-to-end model. No precomputed geometric descriptors or node attributes."""

    def __init__(self, pair_messages=False):
        super().__init__()
        self.pair_messages = pair_messages
        self.centers = nn.Parameter(torch.linspace(0.1, 1.9, 6))
        self.log_width = nn.Parameter(torch.full((6,), -1.4))
        self.edge = nn.Sequential(nn.Linear(8, 12), nn.SiLU(), nn.Linear(12, 8))
        if pair_messages:
            self.path = nn.Linear(8, 4)
            self.fuse = nn.Sequential(nn.Linear(12, 16), nn.SiLU(), nn.Linear(16, 8))
        self.edge_score = nn.Linear(8, 2)
        self.node = nn.Sequential(nn.BatchNorm1d(16, eps=1e-6), nn.Linear(16, 32), nn.SiLU())
        self.layers = nn.ModuleList([ResidualAttention(), ResidualAttention()])
        self.out = nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1))

    @staticmethod
    def common_neighbors(ids, paths):
        # Each (i,j) keeps all paths i -> m <- j with both edges observed.
        n, k = ids.shape
        heads = []
        for x in paths.unbind(-1):
            a = x.new_zeros(n, n).scatter_(1, ids, x)
            heads.append((a @ a.T).gather(1, ids) / k)
        return torch.stack(heads, dim=-1)

    def embed(self, ids, lengths):
        n, k = ids.shape
        ones = lengths.new_ones(n, 1)
        scale2 = lengths.square().mean()
        d = lengths.unsqueeze(-1) / scale2.sqrt()
        rbf = torch.exp(-0.5 * ((d - self.centers) / self.log_width.exp()).square())
        e = self.edge(torch.cat((ones[:, None, :].expand(n, k, 1), d, rbf), -1))
        if self.pair_messages:
            z = self.common_neighbors(ids, self.path(e))
            e = e + self.fuse(torch.cat((e, z), -1))
        bias = self.edge_score(e)
        v = (e.reshape(n, k, 2, 4) * bias.softmax(dim=1)[..., None]).sum(1).flatten(1)
        # Retain absolute features alongside within-graph deviations.
        centered = v - v.mean(0)
        normalized = centered / (centered.square().mean(0) + 1e-6).sqrt()
        return torch.cat((v, normalized), 1), bias, scale2 * (n / k)

    def batch(self, graphs):
        xs, biases, scales = zip(*(self.embed(i, d) for i, d in graphs))
        nodes = self.node(torch.cat(xs)).split([len(x) for x in xs])
        predictions = []
        for (ids, _), h, bias, scale in zip(graphs, nodes, biases, scales):
            states = [h]
            for layer in self.layers:
                h = layer(h, ids, bias)
                states.append(h)
            predictions.append(self.out(torch.cat(states, 1)).flatten() / scale)
        return predictions

    def forward(self, ids, lengths):
        return self.batch([(ids, lengths)])[0]

    @torch.no_grad()
    def predict(self, neighbors, lengths, roots=None):
        if self.training:
            raise RuntimeError("Call eval() before predicting")
        y = self(*graph_tensors(neighbors, lengths)).numpy()
        return y if roots is None else y[np.asarray(roots)]
