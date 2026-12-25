"""Train a rooted curvature predictor on separate graph splits."""

import argparse

import torch

from src.trainers.gnn_trainer import GNNTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--save_dir", default="outputs")
    parser.add_argument("--exp_name")
    parser.add_argument("--architecture", choices=["motif", "gcn", "gat"], default="motif")
    parser.add_argument("--task", choices=["regression", "classification"], default="regression")
    parser.add_argument("--families", nargs="+", help="Optional subset of generated surfaces")
    parser.add_argument("--hidden_channels", type=int, default=32)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--subgraph_k", type=int, default=1, help="Hops for the root encoder")
    parser.add_argument(
        "--scales",
        type=int,
        nargs="+",
        default=[8, 16, 32],
        help="Neighbor ranks for multiscale rooted cliques",
    )
    parser.add_argument("--limit", type=int, default=16, help="Maximum four-cliques per scale")
    parser.add_argument("--roots_per_graph", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=0.002)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--edge_attrs", choices=["affinity", "connectivity", "distance"], default="affinity"
    )
    parser.add_argument("--scale_features", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--degree_features", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--geometric_prior", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=11202022)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.scales != sorted(set(args.scales)) or min(args.scales) < 3 or max(args.scales) > 64:
        parser.error("Use increasing unique scales in [3,64]")
    if min(args.limit, args.epochs, args.hidden_channels, args.num_layers, args.batch_size) < 1:
        parser.error("limit, epochs, width, depth and batch size must be positive")
    if args.architecture == "motif" and not args.scale_features:
        parser.error("The motif model requires scaled features")
    config = vars(args)
    epochs = config.pop("epochs")
    GNNTrainer(**config).train(epochs)


if __name__ == "__main__":
    main()
