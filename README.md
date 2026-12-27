# Scalar curvature from weighted graphs

[Multiscale radius HOMP](radius.ipynb) estimates signed scalar curvature from constant node features, graph connectivity and lengths. On nine fresh torus graphs, it lowered pooled RMSE from 0.5431 to 0.4991 relative to single-radius HOMP. The coordinate-based Jones estimator achieved 0.1495. [Download the full comparison](results/radius_comparison.csv) with all eight methods on the same 36 graphs.

The [setup instructions](#run-on-the-demo-graphs) describe the Python environment. The radius benchmark generates its own surfaces and uses the bundled weights. The separate `python main.py` demo runs [whole-graph kNN HOMP](src/homp2d/whole.py) on the four stored demo graphs after data generation.

## Testing nested radius graphs

Open [radius.ipynb](radius.ipynb) to compare error, sign recovery and inner-rim predictions. The default demo remains kNN HOMP. The [radius benchmark](src/homp2d/benchmark_radius.py) builds the complete radius graphs from the original distances. The fixed 256-neighbor demo files can omit valid radius edges.

The [single-radius model](src/homp2d/radius.py) uses all edges of length at most 1.1. The multiscale model shares the same edge and pair networks across radii 0.55, 0.825 and 1.1. Each radius uses its own RMS distance, degree normalization and two-hop paths. At each node the 16 pooled outer channels receive a weighted sum of the corresponding inner channels. The 32 learned coefficients start at zero, giving the same initial predictions as single-radius HOMP. One shared node network and readout produce the signed scalar, using the outer graph's neighbor means and output scale. An isolated node receives zero pooled messages on that scale. All layers train jointly from constant node features, connectivity and lengths.

[Training](src/homp2d/train_radius.py) uses the same 72 non-torus training and 24 validation graphs, 40 epochs, AdamW schedule, graph order and seeds (47, 53, 71) as the matched HOMP control below. We keep the lowest validation RMSE checkpoint for each run. Training degrees average 38.0, 82.3 and 140.8 from inner to outer, versus 93.3 for kNN. The radius comparison holds the outer edges fixed. The kNN comparison changes the number of edges too.

The original 27 graphs have the same sampling protocol as the attention benchmark below. A separate check adds nine graphs at new major radii 1.9, 2.3 and 2.5 with one draw per radius and condition. The table pools squared errors across all vertices and seeds before taking the square root. A win is a lower graph RMSE for multiscale than single radius with the same initialization. These comparisons reuse graphs across seeds.

| Sample | Condition | kNN | Single radius | Multiscale | Wins |
|---|---|---:|---:|---:|---:|
| Original | Uniform | 0.7169 | 0.5066 | 0.4552 | 27/27 |
| Original | Noisy | 0.7174 | 0.5088 | 0.4591 | 27/27 |
| Original | Uneven | 0.8027 | 0.6362 | 0.6040 | 9/27 |
| Original | Pooled | 0.7468 | 0.5538 | 0.5108 | 63/81 |
| Fresh | Uniform | 0.6933 | 0.4975 | 0.4424 | 9/9 |
| Fresh | Noisy | 0.6937 | 0.4999 | 0.4451 | 9/9 |
| Fresh | Uneven | 0.7690 | 0.6224 | 0.5944 | 3/9 |
| Fresh | Pooled | 0.7196 | 0.5431 | 0.4991 | 21/27 |

Multiscale reduced pooled RMSE by 7.8% on the original graphs and 8.1% on the fresh graphs. It beat single radius in every uniform and noisy comparison. Under uneven sampling, the lower pooled error came from seed 47 alone. Seeds 53 and 71 were worse on every uneven graph.

On the original uniform tori, negative recall increased from 65.7% to 99.8%, while positive recall fell from 100% to 80.2%. The cross-section at major radius 2.3 shows why. The mean multiscale prediction crosses zero too early and still underestimates the magnitude of curvature near the inner rim.

```bash
# Reproduce the notebook's comparisons with the six saved radius fits and kNN controls
python -m src.homp2d.benchmark_radius

# Recreate results/radius_comparison.csv in outputs/radius-benchmark/comparison.csv
python -m src.homp2d.compare_radius --workers 3

# Refit both radius variants in a new directory, then test them
python -m src.homp2d.train_radius --out outputs/radius-refit
python -m src.homp2d.benchmark_radius --weights outputs/radius-refit --out outputs/radius-refit-results

# Run just the multiscale fits
python -m src.homp2d.train_radius --model multi --out outputs/multi-only
```

The benchmark writes `predictions.npz` and `results.json` to `outputs/radius-benchmark` by default. To run a saved model on new data, supply an N × N matrix of unsquared distances in the same units. The model filters all rows at its saved radii.

```python
import numpy as np
from src.homp2d.radius import RadiusHOMP, WEIGHTS

net = RadiusHOMP.load(WEIGHTS / "multi_53.pt")
ids = np.broadcast_to(np.arange(len(distances)), distances.shape)
predictions = net.predict(ids, distances)
```

## Attention and higher-order messages

Open [attention.ipynb](attention.ipynb) for the executed comparison, error by seed and sign diagnostics. These experiments leave the default model unchanged.

Both [attention networks](src/homp2d/attention.py) use constant node features and edge lengths on the full directed graph. The **Edge GAT** learns six radial filters on normalized lengths, pools edge states with two attention heads, and applies two residual attention layers. The readout combines node states from all three depths. The **Pair GAT** also learns four channels of messages over common neighbors. For edge i → j, each channel sums products of learned edge states over i → m ← j and divides by the outdegree. The network fuses these messages into the edge states before attention. All layers train together. Both models retain the graph-wide RMS length normalization and output scale described below. No coordinates, curvature estimates or baseline outputs enter either network. There is no separate smoothing step.

[Training](src/homp2d/train_attention.py) uses the 48 original training graphs plus 24 [deformed spheres](src/homp2d/attention_data.py) with both signs of curvature. Analytic curvature supplies supervision only. The **matched HOMP** retrains the original architecture under the same protocol as the GATs. All three use the same 72 training and 24 validation graphs, each with 1,024 nodes. Each seed (47, 53, 71) runs 40 epochs with AdamW and batches of six full graphs. We retain the epoch with lowest validation RMSE for each fit, then rank architectures by mean validation RMSE. The previous HOMP checkpoint used a different training set and learning rate, so comparing it to the matched HOMP cannot isolate the effect of adding deformed spheres.

### Transfer to unseen tori

Pair GAT won on non-torus validation (mean RMSE 0.6595 vs 0.6676 for Edge GAT and 0.6915 for matched HOMP). The [test](src/homp2d/benchmark_attention.py) uses three major radii (1.8, 2.2, 2.6), unit tube radius, three draws per radius, 5,000 vertices and 256 neighbors. Noisy graphs reuse the clean points with Gaussian coordinate noise of standard deviation 0.02. Uneven sampling uses independent draws. Each entry is the square root of the mean squared error over all vertices, graphs and available seeds. Predictions from different seeds are scored individually.

| Method | Uniform | Noisy | Uneven |
|---|---:|---:|---:|
| Predict zero | 0.7420 | 0.7420 | 0.7397 |
| Previous HOMP (one seed) | 0.7347 | 0.7352 | 0.8223 |
| Matched HOMP | 0.7169 | 0.7174 | 0.8027 |
| Edge GAT | 0.7916 | 0.7917 | 0.7866 |
| Pair GAT | 0.7294 | 0.7298 | 0.7169 |
| Jones (coordinates) | 0.1335 | 0.1311 | 0.2350 |

Pair GAT improved RMSE over matched HOMP on uneven sampling for every seed. Matched HOMP had slightly lower pooled RMSE on the uniform and noisy graphs. On uniform tori, matched HOMP tracked the spatial pattern (mean within-graph Pearson correlation 0.955), but its predictions had mean 0.296 and average within-graph standard deviation 0.094. The true values had mean −0.005 and average standard deviation 0.729. Only 3.8% of negative vertices were identified by matched HOMP and 12.2% by Pair GAT. These fits still struggle with the sign and magnitude of curvature.

```bash
# Replay on fresh torus graphs from fixed seeds using the bundled checkpoints
python -m src.homp2d.benchmark_attention

# Retrain all nine fits in a new folder and benchmark those weights
python -m src.homp2d.train_attention --out outputs/attention-refit
python -m src.homp2d.benchmark_attention --weights outputs/attention-refit --out outputs/attention-refit-results

# Evaluate seed 53 on the four demo graphs after running generate_data.py
python main.py --architecture edge_gat
python main.py --architecture pair_gat
python main.py --architecture homp_control
```

The demo commands accept `--checkpoint` for other seeds. The legacy `--architecture gat` runs a different model. The notebook reads `outputs/attention-benchmark` and regenerates any missing results from the bundled checkpoints.

## Run on the demo graphs

Tested with Python 3.12 and CPU PyTorch 2.8 on Apple silicon. The surface model uses NumPy and SciPy for graph processing and needs no C++ build.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torch-geometric numpy scipy scikit-learn threadpoolctl matplotlib tqdm ipykernel
python generate_data.py
python main.py
```

The generator writes 5,000-point graphs to `data/train` and `data/val`. Use at least 257 points. Spheres and tori use chords. Poincaré disks use geodesic lengths with scalar curvature `2*K`. The default run evaluates the [torus holdout checkpoint](src/homp2d/weights/whole/torus_53.pt) on the four graphs in `data/val`. It also computes [Hickok–Blumberg](https://arxiv.org/abs/2308.02615) on graph cliques and [Jones](https://arxiv.org/abs/2411.04100) on Euclidean point clouds. The disk charts are unsuitable for Jones. Neither baseline feeds the network.

Open [visualize.ipynb](visualize.ipynb) in the same environment and run all cells to view per-graph MSE, maps and distributions from `outputs/whole/*.npz`. Figures go to `outputs/whole/plots/`. The last cells compare held-out families and test what happens when the final layer receives different neighbor states. Use `--exp_name` for separate runs and update `run_dir` in the notebook accordingly.

## Whole-graph training and evaluation

Each edge carries four learned values from a shared network applied to a constant and the edge length divided by the graph's RMS edge length. For each observed edge (i,j), each channel aggregates the products of messages along all directed paths i → m → j. A shared network combines this sum divided by the degree with the direct edge state and normalized length. A node pools its outgoing pair states. The readout sees its hidden state and the mean hidden state of all its neighbors. It produces a signed scalar directly. There is no separate smoother, graph eigensolver, fitted local estimator or postprocessing of predictions.

The fixed output scale is `k / (N * mean(lengths**2))` for N vertices and k neighbors. It accounts for the neighborhood fraction on a two-dimensional sample and makes predictions scale as inverse length squared. This is a modeling assumption. Dense pair products use quadratic memory and cubic time in N. The experiment uses 1,024-node training graphs and up to 8,216 nodes at evaluation.

```bash
# Evaluate the bundled checkpoints, including three previously unseen tori
python -m src.homp2d.benchmark_whole --split demo fresh confirmation

# Fit independently from scratch and replay using the new weights
python -m src.homp2d.train_whole --fold torus sphere disk all --out outputs/whole-refit
python -m src.homp2d.benchmark_whole --weights outputs/whole-refit --out outputs/whole-refit-eval --split demo fresh
python main.py --checkpoint outputs/whole-refit/torus_53.pt --exp_name whole-refit-demo
```

The [training generator](src/homp2d/train_whole.py) never loads `data/train`, where the legacy demo includes a torus. Every fold uses open quadratic and sinusoidal height fields. The primary torus holdout also uses spheres and Poincaré disks. The sphere and disk controls each omit that additional family. The strictest fit (`all`) omits all three evaluation families. No fold uses ring or elliptical tori. Each family contributes 12 full training graphs and four independent model-selection graphs with degrees 40, 64, 96 and 256. We use one graph per included family in each batch, supervise every vertex with MSE and select by validation RMSE over 40 epochs. Checkpoints include the family list, seed, graph counts, selected epoch and training history.

### Results on the four demo graphs

Each number is scalar curvature RMSE for 5,000 vertices with 256 neighbors. The first column uses a single checkpoint throughout. The second uses the corresponding held-out family checkpoint, and the third uses only the two height-field families for training.

| Surface | Torus excluded | Named family excluded | All three excluded | Predict zero |
|---|---:|---:|---:|---:|
| Poincaré disk, K = −0.375 | 0.8845 | 1.1268 | 0.7287 | 0.7500 |
| Poincaré disk, K = −1.875 | 2.9856 | 3.7402 | 3.7135 | 3.7500 |
| Sphere, R = 1.15 | 0.1156 | 1.9275 | 1.4965 | 1.5123 |
| Torus, R = 2.0 | 0.7763 | 0.7763 | 0.7829 | 0.7993 |

The torus holdout tracked variation on the demo torus (correlation 0.917) but identified only 119 of 1,772 negative vertices. On three fresh tori of radii 1.8, 2.2 and 2.6 (tube radius 1), its pooled RMSE was 0.7368 against 0.7475 for zero. This single-seed experiment shows poor transfer of signed curvature. The older model used different features, training families and a second training stage, so the difference cannot be attributed to smoothing alone.

For a custom graph, supply matching N × k arrays of distinct, non-self, zero-based neighbor IDs and positive unsquared lengths.

```python
from src.homp2d.whole import WholeHOMP

predictions = WholeHOMP.load().predict(neighbors, lengths)
```

## Reproduce the archived two-stage experiment

Use `python main.py --architecture homp2d` to replay the archived `wide` checkpoint on the demo graphs. It writes to `outputs/homp2d/`. The original benchmark below uses its own synthetic generators and splits.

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

### Refit the archived model

```bash
python -m src.homp2d.train --seed 53 --workers 3
python main.py --architecture homp2d --checkpoint outputs/homp2d-fit/wide_53.pt --exp_name refit
```

Training generates 72 surfaces of revolution with varied curvature, density and noise. Each surface supplies 128 query locations in four graph views (36,864 patches). After 64 epochs of local training, the smoother trains for 56 epochs on 48 separate surfaces. Each stage selects its epoch using four other surfaces. New fits go to a separate directory, configurable with `--out`. Floating-point differences can change training and checkpoint selection. Use the archived weights for the reference comparison.

### Use the archived model on a custom graph

```python
from src.homp2d.model import SurfaceHOMP

model = SurfaceHOMP()
predictions = model.predict(neighbors, lengths)  # optional roots=[0, 12, 25]
```

Supply matching N × 256 arrays of distinct zero-based neighbor indices excluding self and finite, positive, unsquared lengths. Use consistent lengths for reciprocal edges. The extractor retains mutually connected neighbors using observed edges in either direction. The model assumes a two-dimensional surface with locally dense neighborhoods. Run `python -m unittest discover -s tests` for quick prediction, relabeling and scaling checks.

## Other models

- `python main.py --architecture homp` retains the previous mixed-dimension model (seed 47) with four fine-tuning epochs. Add `--epochs 0` for its unmodified checkpoint. Results go to `outputs/homp/`.
- The original GCN/GAT experiments use the legacy environment in `requirements.txt`, `--features` during generation and `--architecture gcn` or `--architecture gat` during training.
