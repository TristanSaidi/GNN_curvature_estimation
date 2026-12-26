# Scalar curvature from weighted graphs

The default predictor is the two-dimensional **HOMP-connectivity** model (`wide`, seed 53). It uses only a directed 256-nearest-neighbor graph with positive edge lengths. The local network uses the two leading spectral modes of a rooted distance matrix, then learns to combine higher-order pair interactions. A second network learns how much to smooth over 4, 8, 16, 32 and 64 neighbors. The target is scalar curvature, twice Gaussian curvature on these surfaces.

## Run on the demo graphs

Tested with Python 3.12 and CPU PyTorch 2.8 on Apple silicon. The surface model uses NumPy and SciPy for graph processing and needs no C++ build.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torch-geometric numpy scipy scikit-learn threadpoolctl matplotlib tqdm ipykernel
python generate_data.py
python main.py
```

The generator writes 5,000-point graphs to `data/train` and `data/val`. Use at least 257 points. Spheres and tori use chords. Poincaré disks use geodesic lengths with scalar curvature `2*K`. The default run evaluates the frozen [selected checkpoint](src/homp2d/weights/selected.pt) on `data/val`. It also computes [Hickok–Blumberg](https://arxiv.org/abs/2308.02615) on graph cliques and [Jones](https://arxiv.org/abs/2411.04100) on Euclidean point clouds. The disk charts are unsuitable for Jones. Neither baseline feeds the network.

Open [visualize.ipynb](visualize.ipynb) in the same environment and run all cells to view per-graph MSE, maps and distributions from `outputs/homp2d/*.npz`. Figures go to `outputs/homp2d/plots/`. Use `--exp_name` for separate runs and update `run_dir` in the notebook accordingly.

## Reproduce the original experiment

The experiment has its own synthetic generators and splits. Run it directly without creating the demo graphs.

```bash
python -m src.homp2d.verify --split both --workers 3
```

This regenerates every graph and runs the three archived checkpoints on the CPU. The verifier compares predictions and RMSE against [reference.npz](src/homp2d/reference.npz), which contains only truth and model predictions from the archive's `saved/results.csv.gz` (degree 256) and `saved/confirmation_predictions.csv`. The array for each condition has shape (54 graphs, 24 queries, 4 columns) with columns truth, seed 47, seed 53 and seed 71. The model never reads the references. Per-query tolerances are 3e-5 absolute and relative. The absolute RMSE tolerance is 1e-5.

Each entry below is **RMSE**. Selected uses the single validation-selected model. Pooled takes the square root after averaging squared errors across all queries and all three seeds.

| Condition | Original selected | Original pooled | Confirmation selected | Confirmation pooled |
|---|---:|---:|---:|---:|
| Geodesic | 0.028249 | 0.029460 | 0.028310 | 0.024985 |
| Geodesic, 0.1% edge noise | 0.036184 | 0.037235 | 0.035658 | 0.033836 |
| Euclidean chords | 0.073333 | 0.065867 | 0.070621 | 0.064007 |
| Chords, coordinate noise SD 0.02 | 0.123054 | 0.151329 | 0.121296 | 0.147593 |
| Spatially varying coordinate noise | 0.178711 | 0.203230 | 0.173968 | 0.200615 |

The original 864 queries per condition informed architecture development. The confirmation split uses 432 fresh queries per condition after model selection. For the first four rows, a ring torus of radii 2 and 1 has 8,192 samples plus 24 queries per graph, with outer-heavy, inner-heavy and oscillatory densities. The last row uses a second torus, an ellipsoid and a cylinder. The 5,000-point demo is a separate evaluation.

## Fit the surface model from scratch

```bash
python -m src.homp2d.train --seed 53 --workers 3
python main.py --checkpoint outputs/homp2d-fit/wide_53.pt --exp_name refit
```

Training generates 72 surfaces of revolution with varied curvature, density and noise. Each surface supplies 128 query locations in four graph views (36,864 patches). After 64 epochs of local training, the smoother trains for 56 epochs on 48 separate surfaces. Each stage selects its epoch using four other surfaces. New fits go to a separate directory, configurable with `--out`. Floating-point differences can change training and checkpoint selection. Use the archived weights for the reference comparison.

## Use a custom graph

```python
from src.homp2d.model import SurfaceHOMP

model = SurfaceHOMP()
predictions = model.predict(neighbors, lengths)  # optional roots=[0, 12, 25]
```

Supply matching N × 256 arrays of distinct zero-based neighbor indices excluding self and finite, positive, unsquared lengths. Use consistent lengths for reciprocal edges. The extractor retains mutually connected neighbors using observed edges in either direction. The model assumes a two-dimensional surface with locally dense neighborhoods. Run `python -m unittest discover -s tests` for quick prediction, relabeling and scaling checks.

## Other models

- `python main.py --architecture homp` retains the previous mixed-dimension model (seed 47) with four fine-tuning epochs. Add `--epochs 0` for its unmodified checkpoint. Results go to `outputs/homp/`.
- The original GCN/GAT experiments use the legacy environment in `requirements.txt`, `--features` during generation and `--architecture gcn` or `--architecture gat` during training.
