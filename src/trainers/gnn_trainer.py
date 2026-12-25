"""Select a checkpoint by validation loss, then score the reserved test graphs."""

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tensorboardX import SummaryWriter
from torch.nn import functional as F
from torch_geometric.loader import DataLoader

from src.datasets.dataset import ManifoldGraphDataset
from src.models.gnn import CurvatureGNN, physical_prediction, uniform_prior


def summarize(predictions, classification):
    metrics = {}
    for name, entries in predictions.items():
        pred, target = np.array(entries).T
        stats = {"n": len(pred)}
        if classification:
            stats["accuracy"] = float((pred == target).mean())
        else:
            stats["rmse"] = float(np.sqrt(np.mean((pred - target) ** 2)))
            stats["mae"] = float(np.mean(np.abs(pred - target)))
        metrics[name] = stats
    return metrics


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    classification = model.task == "classification"
    rows, baseline = defaultdict(list), defaultdict(list)
    loss, count = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        out = model(batch)
        if classification:
            loss += F.cross_entropy(out, batch.y, reduction="sum").item()
            pred, target = out.argmax(1), batch.y
        else:
            pred, target = physical_prediction(out, batch), batch.scalar
            loss += F.mse_loss(pred, target, reduction="sum").item()
        count += len(target)
        for fam, p, y in zip(batch.family, pred.tolist(), target.tolist()):
            rows["all"].append((p, y))
            rows[fam].append((p, y))
        if model.use_prior and not classification:
            geo = physical_prediction(uniform_prior(batch), batch)
            for fam, p, y, ok in zip(
                batch.family, geo.tolist(), target.tolist(), batch.prior_mask.any(1).tolist()
            ):
                if ok:
                    baseline["all"].append((p, y))
                    baseline[fam].append((p, y))
    result = {"loss": loss / count, "model": summarize(rows, classification)}
    if baseline:
        result["geometry_only"] = summarize(baseline, False)
    return result


def load_checkpoint(path, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=True)
    model = CurvatureGNN(**state["model_args"]).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, state["patch_args"]


class GNNTrainer:
    def __init__(
        self,
        data_dir,
        save_dir,
        exp_name,
        architecture,
        task,
        subgraph_k,
        scale_features,
        edge_attrs,
        degree_features,
        hidden_channels,
        num_layers,
        dropout,
        batch_size,
        learning_rate,
        device,
        seed,
        scales,
        limit,
        geometric_prior,
        roots_per_graph,
        families=None,
    ):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.seed = seed
        self.device = device
        self.path = Path(save_dir) / (exp_name or architecture)
        (self.path / "nn").mkdir(parents=True, exist_ok=True)
        self.checkpoint = self.path / "nn" / "best_val.pt"
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.patch_args = {
            "subgraph_k": subgraph_k,
            "scale_features": scale_features,
            "degree_features": degree_features,
            "task": task,
            "edge_attrs": edge_attrs,
            "scales": tuple(scales) if architecture == "motif" else (),
            "limit": limit,
        }
        self.data_args = dict(roots_per_graph=roots_per_graph, families=families, **self.patch_args)
        self.train_loader = self.loader("train", 0)
        self.val_loader = self.loader("val", 1)
        self.model_args = {
            "in_channels": self.train_loader.dataset.num_node_features,
            "architecture": architecture,
            "task": task,
            "edge_attrs": edge_attrs,
            "hidden_channels": hidden_channels,
            "num_layers": num_layers,
            "dropout": dropout,
            "geometric_prior": geometric_prior,
        }
        self.model = CurvatureGNN(**self.model_args).to(device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=learning_rate, weight_decay=0.001
        )

    def loader(self, split, offset):
        data = ManifoldGraphDataset(
            self.data_dir / split, seed=self.seed + offset, **self.data_args
        )
        print(f"{split}  {len(data.graphs)} graphs, {len(data)} roots", flush=True)
        if (
            split != "train"
            and data.num_node_features != self.train_loader.dataset.num_node_features
        ):
            raise ValueError("Incompatible node features across splits")
        return DataLoader(
            data,
            batch_size=self.batch_size,
            shuffle=split == "train",
            generator=torch.Generator().manual_seed(self.seed + offset),
        )

    def train_epoch(self):
        self.model.train()
        loss_sum = 0.0
        for batch in self.train_loader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            if self.model.task == "classification":
                loss = F.cross_entropy(self.model(batch), batch.y)
            elif self.model.use_prior:
                out, backup = self.model(batch, return_aux=True)
                loss = F.mse_loss(out, batch.y) + F.mse_loss(backup, batch.y)
            else:
                loss = F.mse_loss(self.model(batch), batch.y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            self.optimizer.step()
            loss_sum += loss.item() * batch.num_graphs
        return loss_sum / len(self.train_loader.dataset)

    def train(self, epochs):
        best = float("inf")
        with SummaryWriter(str(self.path / "logs")) as writer:
            for epoch in range(1, epochs + 1):
                train_loss = self.train_epoch()
                val = evaluate(self.model, self.val_loader, self.device)
                writer.add_scalar("train/objective", train_loss, epoch)
                writer.add_scalar("val/loss", val["loss"], epoch)
                print(
                    f"epoch {epoch}  train={train_loss:.6g}  val={val['model']['all']}", flush=True
                )
                if not np.isfinite(val["loss"]):
                    raise FloatingPointError("Non-finite validation loss")
                if val["loss"] < best:
                    best, best_epoch, best_val = val["loss"], epoch, val
                    torch.save(
                        {
                            "model": self.model.state_dict(),
                            "model_args": self.model_args,
                            "patch_args": self.patch_args,
                            "epoch": epoch,
                            "seed": self.seed,
                        },
                        self.checkpoint,
                    )
        self.model, _ = load_checkpoint(self.checkpoint, self.device)
        result = {
            "epoch": best_epoch,
            "seed": self.seed,
            "validation": best_val,
            "model_args": self.model_args,
            "data_args": self.data_args,
        }
        if (self.data_dir / "test").is_dir():
            result["test"] = evaluate(self.model, self.loader("test", 2), self.device)
            print(json.dumps(result["test"], indent=2))
        (self.path / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
