# Scalar Curvature Estimation with Graph Neural Networks

## Setup

For the default experiment, install the following packages (tested with Python 3.12 and CPU PyTorch 2.8).

```bash
python -m pip install torch torch-geometric numpy scipy scikit-learn threadpoolctl matplotlib tqdm
```

## Usage

```bash
python generate_data.py
python main.py
```

The generator writes 256-nearest-neighbor graphs under `data/train` and `data/val`. Use at least 257 points. Spheres and tori use chord lengths. Poincaré disks use geodesic lengths and scalar curvature `2*K` for Gaussian curvature `K`.

Regression starts from `src/models/homp.pt` (mixed dimensions, seed 47, epoch 16). HOMP uses only neighbor indices and lengths. It pools graph triangles and spectral features from connected neighbor pairs, then combines each root with its eight nearest neighbors. The scalar prediction scales as inverse squared length.

By default `main.py` fine-tunes for four epochs and keeps the lowest validation MSE, including the starting fit. Use `--epochs 0` to evaluate the bundled weights unchanged. The selected weights go to `outputs/homp/nn/best_val.pt`. Each validation graph gets an NPZ file in `outputs/homp/` with coordinates, truth and per-node predictions. Use `--exp_name` to keep runs separate.

After model selection, [Hickok–Blumberg](https://arxiv.org/abs/2308.02615) fits volume growth on graph cliques. [Jones](https://arxiv.org/abs/2411.04100) uses the Euclidean point cloud, so it is omitted for Poincaré graphs. Both estimate dimension. Undefined estimates are recorded as NaN. The reported errors are validation scores.

For the original GCN/GAT experiments and notebook, keep the original environment in `requirements.txt` and select `--features` during generation and `--architecture gcn` or `--architecture gat` during training.
