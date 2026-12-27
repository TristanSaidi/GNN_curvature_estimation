import argparse
import torch
import sys

def main() -> int:
    parser = argparse.ArgumentParser(
        description='Predict scalar curvature on weighted graphs')
    parser.add_argument(
        '--task',
        default='regression',
        choices=['regression', 'classification'],
        help='type of task to perform'
    )
    parser.add_argument(
        '--data_dir',
        default='data',
        help='path to data files'
    )
    parser.add_argument(
        '--save_dir',
        default='outputs',
        help='path to saved model files'
    )
    parser.add_argument(
        '--exp_name',
        default=None,
        help='name of experiment'
    )
    parser.add_argument(
        '--architecture',
        default=None,
        choices=['whole', 'edge_gat', 'pair_gat', 'homp_control', 'homp2d', 'homp', 'gcn', 'gat'],
        help='whole (default) runs graph HOMP. edge_gat, pair_gat and homp_control run the attention comparison. homp2d replays the archived two-stage model.'
    )
    parser.add_argument('--checkpoint', help='override the selected surface network checkpoint')
    parser.add_argument(
        '--hidden_channels',
        default=100,
        type=int,
        help='number of hidden channels in model'
    )
    parser.add_argument(
        '--epochs',
        default=None,
        type=int,
        help='0 for surface models, 4 for mixed HOMP, 100 for GCN/GAT'
    )
    parser.add_argument(
        '--batch_size',
        default=None,
        type=int,
        help='mini-batch size (256 for HOMP, 32 for GCN/GAT)'
    )
    parser.add_argument(
        '--subgraph_k',
        default=5,
        type=int,
        help='number of hops to use in constructing subgraphs'
    )
    parser.add_argument(
        '--learning_rate',
        default=1e-4,
        type=float,
        help='learning rate for optimizer'
    )
    parser.add_argument(
        '--scale_features',
        action='store_true'
    )
    parser.add_argument(
        '--edge_attrs',
        default='distance',
        choices=['distance', 'connectivity', 'affinity'],
    )
    parser.add_argument(
        '--degree_features',
        default=False,
        type=bool,
        help='whether to use degree features in GAT model'
    )
    parser.add_argument(
        '--num_layers',
        default=5,
        type=int,
        help='number of layers in model'
    )
    parser.add_argument(
        '--dropout',
        default=0.1,
        type=float,
        help='dropout rate to use in model'
    )
    parser.add_argument(
        '--split',
        default=0.8,
        type=float,
        help='proportion of data to use for training (only used if manifold_split is False)'
    )
    parser.add_argument(
        '--manifold_split',
        default=True,
        type=bool,
        help='whether to split data by manifold'
    )
    parser.add_argument(
        '--seed',
        default=11202022,
        type=int,
        help='random seed to be used in numpy and torch'
    )
    parser.add_argument(
        '--device',
        default='cuda' if torch.cuda.is_available() else 'cpu',
        type=str,
        help='cpu or gpu ID to use'
    )

    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 0:
        parser.error('epochs cannot be negative')
    if args.task == 'classification' and args.architecture in (None, 'gcn'):
        args.architecture = 'gcn_clf'
    args.architecture = args.architecture or 'whole'
    args.exp_name = args.exp_name or args.architecture
    if args.architecture in ('whole', 'homp2d', 'edge_gat', 'pair_gat', 'homp_control'):
        if args.task != 'regression' or args.edge_attrs != 'distance':
            parser.error('HOMP 2D requires regression on edge lengths')
        if args.epochs:
            module = {'whole': 'train_whole', 'homp2d': 'train'}.get(args.architecture, 'train_attention')
            parser.error(f'To fit this model run python -m src.homp2d.{module}')
        from src.trainers.homp import run_surface
        run_surface(args)
        return 0
    if args.checkpoint:
        parser.error('--checkpoint is for surface models only')
    if args.batch_size is None:
        args.batch_size = 256 if args.architecture == 'homp' else 32
    if args.architecture == 'homp':
        if args.epochs is None:
            args.epochs = 4
        if args.task != 'regression' or args.edge_attrs != 'distance':
            parser.error('HOMP requires regression on edge lengths')
        from src.trainers.homp import run
        torch.manual_seed(args.seed)
        run(args)
        return 0

    from src.trainers.gnn_trainer import GNNTrainer
    configs = args.__dict__
    # for repeatability
    torch.manual_seed(configs.pop('seed'))

    epochs = configs.pop('epochs')
    trainer = GNNTrainer(**configs)
    trainer.train(100 if epochs is None else epochs)
    return 0


if __name__ == '__main__':
    sys.exit(main())
