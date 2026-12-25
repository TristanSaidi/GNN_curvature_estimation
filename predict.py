"""Predict in original units, keeping the row index of every point."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from src.datasets.dataset import load_graph, make_patch
from src.graphs import symmetric_graph
from src.models.gnn import physical_prediction
from src.trainers.gnn_trainer import load_checkpoint


@torch.no_grad()
def predict_graph(checkpoint, path, *, batch_size=32, device="cpu", interior_only=False):
    """Return coordinates, truth and predictions in input order. Skipped rows are NaN."""
    model, args = load_checkpoint(checkpoint, device)
    record = load_graph(path)
    graph = record["graph"]
    adj = symmetric_graph(graph.edge_index, graph.edge_attr, graph.num_nodes)
    keep = np.diff(adj.indptr) > 0
    if interior_only:
        keep &= graph.interior.numpy()
    target = graph.y.flatten().numpy()
    if model.task == "classification":
        target = np.sign(target)
    output = _infer(model, args, record, adj, keep, batch_size, device)
    return record["coords"].numpy(), target, output


@torch.no_grad()
def predict_edges(
    checkpoint, edge_index, lengths, num_nodes, *, metric, batch_size=32, device="cpu"
):
    """Run a motif checkpoint on a weighted kNN graph, without labels or coordinates.

    Pass [2, E] integer vertex indices and E positive metric lengths. Every vertex
    must have enough distinct neighbors to reconstruct its radial features.
    """
    model, args = load_checkpoint(checkpoint, device)
    if model.motifs is None or metric not in ("intrinsic", "chord"):
        raise ValueError("Use a motif checkpoint and specify intrinsic or chord distances")
    edge_index = torch.as_tensor(edge_index, dtype=torch.long, device="cpu")
    lengths = torch.as_tensor(lengths, dtype=torch.float64, device="cpu").flatten()
    if edge_index.shape != (2, len(lengths)) or num_nodes < 2:
        raise ValueError("Expected edge_index with shape [2, E] and at least two vertices")
    if ((edge_index < 0) | (edge_index >= num_nodes)).any() or (
        edge_index[0] == edge_index[1]
    ).any():
        raise ValueError("Use zero-based vertex indices and omit self-loops")
    adj = symmetric_graph(edge_index, lengths, num_nodes)
    count = model.encoder.embed.in_features - 2 - int(args["degree_features"])
    if np.min(np.diff(adj.indptr)) < count:
        raise ValueError(f"Need at least {count} distinct neighbors per vertex")
    ranks = np.zeros((num_nodes, count + 1))
    for i in range(num_nodes):
        start, end = adj.indptr[i : i + 2]
        ranks[i, 1:] = np.sort(adj.data[start:end])[:count]
    x = torch.from_numpy(ranks)
    record = {
        "graph": Data(x=x, radius=x[:, -1]),
        "features": "nbr_distances",
        "metric": metric,
        "family": "unlabeled",
    }
    return _infer(model, args, record, adj, np.ones(num_nodes, bool), batch_size, device)


def _infer(model, args, record, adj, keep, batch_size, device):
    ids = np.flatnonzero(keep)
    output = np.full(len(keep), np.nan)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    for start in range(0, len(ids), batch_size):
        selected = ids[start : start + batch_size]
        patches = [make_patch(record, adj, int(i), **args) for i in selected]
        data = Batch.from_data_list(patches).to(device)
        result = model(data)
        if model.task == "classification":
            output[selected] = result.argmax(-1).cpu().numpy() - 1
        else:
            output[selected] = physical_prediction(result, data).cpu().numpy()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", default="predictions.npz")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--interior_only", action="store_true")
    args = vars(parser.parse_args())
    output = args.pop("output")
    coords, truth, pred = predict_graph(**args)
    np.savez(output, coords=coords, truth=truth, prediction=pred)


if __name__ == "__main__":
    main()
