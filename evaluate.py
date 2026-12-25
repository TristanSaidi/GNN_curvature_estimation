"""Re-evaluate a saved experiment on independent graphs using its root sampling settings."""
import argparse
import json
from pathlib import Path

from torch_geometric.loader import DataLoader

from src.datasets.dataset import ManifoldGraphDataset
from src.trainers.gnn_trainer import evaluate, load_checkpoint


def score(experiment, directory, device="cpu"):
    metadata = json.loads((experiment / "metrics.json").read_text())
    model, _ = load_checkpoint(experiment / "nn" / "best_val.pt", device)
    dataset = ManifoldGraphDataset(directory, seed=metadata["seed"] + 2, **metadata["data_args"])
    return evaluate(model, DataLoader(dataset, batch_size=32), device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--directory", type=Path, default=Path("data/test"))
    parser.add_argument("--device", default="cpu")
    print(json.dumps(score(**vars(parser.parse_args())), indent=2))
