"""Sample independent roots per graph. Keep complete graphs in one split."""

from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from src.geometry import motifs
from src.graphs import symmetric_graph


def load_graph(path):
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record.get("version") != 2:
        raise ValueError("Regenerate old graph files with generate_data.py")
    return {**record, "graph": Data.from_dict(record["graph"])}


def patch_nodes(adj, root, hops):
    seen = np.zeros(adj.shape[0], bool)
    seen[root] = True
    frontier = [root]
    for _ in range(hops):
        neighbors = np.unique(adj[frontier].indices)
        frontier = neighbors[~seen[neighbors]]
        if not len(frontier):
            break
        seen[frontier] = True
    return np.flatnonzero(seen)


def make_patch(
    record,
    adj,
    root,
    *,
    subgraph_k=1,
    scale_features=True,
    edge_attrs="affinity",
    degree_features=False,
    task="regression",
    scales=(8, 16, 32),
    limit=16,
):
    graph = record["graph"]
    scale = float(graph.radius[root]) if scale_features else 1.0
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Root must have positive finite scale")
    ids = patch_nodes(adj, root, subgraph_k)
    local = adj[ids][:, ids].tocoo()
    edges = torch.from_numpy(np.stack((local.row, local.col))).long()
    length = torch.from_numpy(local.data).reshape(-1, 1) / scale
    if edge_attrs == "affinity":
        attr = torch.exp(-0.5 * length.square())
    elif edge_attrs == "connectivity":
        attr = torch.ones_like(length)
    elif edge_attrs == "distance":
        attr = length
    else:
        raise ValueError(f"Unsupported edge attributes {edge_attrs}")
    center = torch.from_numpy(ids == root)
    x = graph.x[ids].double()
    if record["features"] == "nbr_distances":
        x = x / scale
    x = torch.cat((x, center[:, None]), dim=1)
    if degree_features:
        degree = torch.bincount(edges[0], minlength=len(ids)).double()
        x = torch.cat((x, degree.log1p()[:, None]), dim=1)
    extra = {}
    if graph.y is not None:
        raw_y = graph.y[root].reshape(1).float()
        extra["scalar"] = raw_y
        extra["y"] = (raw_y.sign().long() + 1) if task == "classification" else raw_y * scale**2
    if scales:
        if not scale_features or record["features"] != "nbr_distances":
            raise ValueError("The motif model requires scaled neighbor-distance features")
        start, stop = adj.indptr[root : root + 2]
        near = np.argsort(adj.data[start:stop])[: max(scales)] + start
        nbrs = adj.indices[near]
        d = adj[nbrs][:, nbrs].toarray() / scale
        extra.update(motifs(adj.data[near] / scale, d, scales, limit, record["metric"]))
    return Data(
        x=x.float(),
        edge_index=edges,
        edge_attr=attr.float(),
        edge_length=length.float(),
        root_mask=center,
        root_id=int(root),
        scale=torch.tensor([scale]),
        family=record["family"],
        **extra,
    )


class ManifoldGraphDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        directory,
        *,
        roots_per_graph=32,
        seed=0,
        avoid_boundary=True,
        families=None,
        **patch_args,
    ):
        if patch_args.get("subgraph_k", 1) < 1:
            raise ValueError("Specify at least one hop")
        if roots_per_graph < 1:
            raise ValueError("roots_per_graph must be positive")
        rng = np.random.default_rng(seed)
        self.data = []
        self.graphs = []
        for path in sorted(Path(directory).glob("*.pt")):
            record = load_graph(path)
            if families and record["family"] not in families:
                continue
            graph = record["graph"]
            adj = symmetric_graph(graph.edge_index, graph.edge_attr, graph.num_nodes)
            eligible = np.diff(adj.indptr) > 0
            if avoid_boundary:
                eligible &= graph.interior.numpy()
            pool = np.flatnonzero(eligible)
            if not len(pool):
                raise ValueError(f"No eligible roots in {path}. Check sampling and graph radius.")
            chosen = rng.choice(pool, min(roots_per_graph, len(pool)), replace=False)
            self.graphs.append(path.name)
            for root in chosen:
                self.data.append(make_patch(record, adj, int(root), **patch_args))
        if not self.data:
            raise ValueError(f"No matching graphs in {directory}. Run generate_data.py first.")
        self.num_node_features = self.data[0].num_node_features
        if any(p.num_node_features != self.num_node_features for p in self.data):
            raise ValueError("Inconsistent node feature dimensions across graphs")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]
