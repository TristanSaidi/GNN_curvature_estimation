"""Rooted GCN, GAT, and multiscale triangle-to-quadruple message passing."""

import torch
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, global_mean_pool


def mlp(n, width, out):
    return nn.Sequential(nn.Linear(n, width), nn.SiLU(), nn.Linear(width, out))


def physical_prediction(pred, data):
    """Map normalized scalar S'=a²S back to the input length units."""
    return pred.reshape(-1) / data.scale.reshape(-1).square()


def uniform_prior(data):
    valid = data.prior_mask
    return (data.prior * valid).sum(-1) / valid.sum(-1).clamp_min(1)


class RootEncoder(nn.Module):
    def __init__(self, in_channels, width, depth, dropout, kind, edge_attrs):
        super().__init__()
        self.kind = kind
        self.edge_attrs = edge_attrs
        self.embed = nn.Linear(in_channels, width)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(depth):
            if kind == "gat":
                layer = GATConv(width, width, edge_dim=1, dropout=dropout, fill_value=0.0)
            else:
                layer = GCNConv(width, width, normalize=True, add_self_loops=True)
            self.layers.append(layer)
            self.norms.append(nn.LayerNorm(width))
        self.dropout = nn.Dropout(dropout)
        self.out = mlp(2 * width, width, width)

    def forward(self, data):
        h = self.embed(data.x)
        attr = data.edge_attr
        if self.kind != "gat":
            # Raw lengths are descriptors, not propagation strengths.
            attr = attr.flatten()
            if self.edge_attrs == "distance":
                attr = 1 / (1 + attr)
        for layer, norm in zip(self.layers, self.norms):
            msg = layer(h, data.edge_index, attr)
            h = norm(h + self.dropout(torch.nn.functional.silu(msg)))
        pool = global_mean_pool(h, data.batch)
        return self.out(torch.cat((h[data.root_mask], pool), dim=-1))


class MotifEncoder(nn.Module):
    """Shared maps on triangles, four-cliques and scales, pooled at the marked root."""

    def __init__(self, width, use_prior):
        super().__init__()
        self.use_prior = use_prior
        self.triangle = mlp(4, width, width)
        self.quad = mlp(width + 3, width, width)
        self.scale = mlp(2 * width + 2, width, width)
        self.attention = nn.Linear(width, 1)
        self.calibration = nn.Linear(width, 1)
        nn.init.zeros_(self.calibration.bias)
        nn.init.normal_(self.calibration.weight, std=0.01)

    def forward(self, data, root):
        # [graphs, scales, quadruples, 3 triangles, channels]
        tri = self.triangle(data.triangle).mean(-2)
        quad = self.quad(torch.cat((tri, data.quad), dim=-1))
        mask = data.motif_mask.unsqueeze(-1)
        message = (quad * mask).sum(-2) / mask.sum(-2).clamp_min(1)
        context = root[:, None, :].expand_as(message)
        use = data.prior_mask if self.use_prior else data.motif_mask.any(-1)
        value = data.prior if self.use_prior else torch.zeros_like(data.prior)
        state = self.scale(torch.cat((message, context, value[..., None], use[..., None]), -1))
        score = self.attention(state).squeeze(-1)
        # With no usable clique, fall back to the learned root head.
        weights = score.masked_fill(~use, -1.0e9).softmax(-1) * use
        pooled = (state * weights.unsqueeze(-1)).sum(1)
        correction = 0.5 * torch.tanh(self.calibration(state).squeeze(-1))
        estimate = (weights * value * (1 + correction)).sum(-1)
        return pooled, estimate, use.any(-1)


class CurvatureGNN(nn.Module):
    """Returns dimensionless regression outputs or three curvature-sign logits."""

    def __init__(
        self,
        in_channels,
        architecture="motif",
        hidden_channels=32,
        num_layers=2,
        dropout=0.1,
        edge_attrs="affinity",
        task="regression",
        geometric_prior=True,
    ):
        super().__init__()
        if architecture not in ("motif", "gcn", "gat"):
            raise ValueError(f"Unknown architecture {architecture}")
        self.task = task
        self.use_prior = geometric_prior and architecture == "motif"
        self.encoder = RootEncoder(
            in_channels, hidden_channels, num_layers, dropout, architecture, edge_attrs
        )
        self.motifs = (
            MotifEncoder(hidden_channels, self.use_prior) if architecture == "motif" else None
        )
        self.head = mlp(hidden_channels, hidden_channels, 3 if task == "classification" else 1)

    def forward(self, data, *, return_aux=False):
        root = self.encoder(data)
        if self.motifs is not None:
            message, estimate, valid = self.motifs(data, root)
            root = root + message
        out = self.head(root)
        if self.task == "classification":
            return out
        if self.use_prior:
            pred = torch.where(valid, estimate, out.flatten())
            if return_aux:
                # Many training sets have no missing cliques. Fit the backup
                # regressor even then, without changing the geometry encoder.
                return pred, self.head(root.detach()).flatten()
            return pred
        return out.flatten()
