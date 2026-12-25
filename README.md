# Scalar curvature from weighted neighborhood graphs

Estimate scalar curvature at a marked vertex on a two-dimensional surface. The default model combines a rooted GCN, messages from triangles and four-cliques at multiple distance scales, and explicit geometric estimates computed from the edge lengths. A separate training option removes the explicit estimates.

## Run

Use a new environment with Python 3.11 or 3.12. The CPU experiment below used Python 3.12, PyTorch 2.8.0 and PyTorch Geometric 2.6.1.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python generate_data.py
python main.py --epochs 15 --device cpu
python evaluate.py outputs/motif
python predict.py outputs/motif/nn/best_val.pt data/test/torus_06_00.pt
```

For GPU training, install a matching PyTorch wheel and use `--device cuda`. Training saves the best validation checkpoint, TensorBoard logs and `metrics.json` in the experiment folder. `evaluate.py` reconstructs the held-out root sample. `predict.py` produces an NPZ with coordinates, truth and predictions in original vertex order. Use `--interior_only` to skip boundary vertices. Skipped rows are NaN. The optional `visualize.ipynb` plots the saved model's predictions.

**Migration.** Regenerate graph files in an empty directory. Version 2 stores plain tensors, explicit metric metadata, a boundary mask and corrected scalar labels. Earlier graphs, model classes and checkpoints use different conventions and shapes. Train, validation and test now use independent graphs. The old random patch split has been removed to avoid evaluating on overlapping neighborhoods. Use `--output_dir` during generation and the same path as `--data_dir` during training.

### Compare the models

Run these commands on the same generated data. Each command has its own output directory.

```bash
python main.py --epochs 15 --device cpu --architecture gcn
python main.py --epochs 15 --device cpu --architecture gat
python main.py --epochs 15 --device cpu --architecture motif --no-geometric_prior --exp_name learned
```

The hybrid run also reports an untrained baseline, the uniform mean over available geometric estimates, with its own sample count. For sign classification use `--task classification --exp_name signs`. The labels correspond to negative, zero and positive curvature. Evaluation sums correct predictions across all batches and weights losses by the number of roots.

### Inference with only edges

```python
from predict import predict_edges

scalar = predict_edges(
    "outputs/motif/nn/best_val.pt", edge_index, lengths, num_nodes,
    metric="intrinsic",  # or "chord" for Euclidean lengths on surfaces in R^3
)
```

Supply a 2-by-E array of zero-based vertex indices, no self-loops, and E positive lengths. Keep float64 precision for distances. Use a kNN graph with enough neighbors to reproduce the training ranks (32 neighbors recommended, at least 20 distinct neighbors per vertex for the default radial features). Coordinates, surface family, sampling density and curvature labels are unnecessary. The metric type must be known. A graph with only binary connectivity does not fix a physical curvature scale.

## Geometry and architecture

- **Metric graph.** The default is a 32-NN graph. Reciprocal edge lengths are averaged on symmetrization. Poincaré disks, spheres and Euclidean disks have intrinsic distances. Tori, hyperboloids and saddles have Euclidean chords. Use `--sphere_metric chord` to generate spheres with chord distances. The synthetic generator knows the underlying metric when it computes the edge lengths.
- **Scale.** Let $a$ be the distance to the 20th neighbor. Normalize all length features by $a$ and train on $a^2 S$. Unscale predictions by dividing by $a^2$ before evaluation. The scalar target is $S=2K$ throughout. Uniformly multiplying lengths by $s$ divides the prediction by $s^2$ for the same topology and the default features.
- **Root encoder.** A binary channel identifies the center. Its hidden state is concatenated with a graph mean. The GCN uses self-loops, symmetric degree normalization and Gaussian affinities. The GAT uses a one-dimensional edge projection. Both use residual connections. `--subgraph_k` sets the hop count for this encoder.
- **Higher-order messages.** For each of the nearest 8, 16 and 32 neighbors around a root, consider the induced subgraph on that prefix plus the root. Each complete rooted four-clique supplies three triangles. A shared MLP embeds unordered triangle lengths and the Euclidean comparison cosine. These embeddings are averaged and combined with a Gram determinant, its derivative and a chord indicator. The network pools four-cliques at each scale, then learns attention across scales conditioned on the root state. By default it retains at most 16 four-cliques per scale, ranked by absolute determinant derivative. `--scales` and `--limit` control these choices. Scales larger than the available degree use all available neighbors.
- **Intrinsic estimate.** For a triangle with normalized ray lengths $u,v$ and opposite side $w$, let $c=(u^2+v^2-w^2)/(2uv)$. The cosine in the curvature-$K$ comparison space has derivative $-uv(1-c^2)/6$ at zero. Let $F(K)$ be the determinant of the Gram matrix of the three unit rays reconstructed using these cosines. In two dimensions the tangent Gram matrix has rank at most two. Linearizing $F(K)=0$ gives the scalar estimate $-2F(0)/F'(0)$. Take the median over well-conditioned candidates at each scale. This is a local approximation.
- **Chord estimate.** For each scale, greedily select a clique in radial order. Recover root-relative coordinates up to an orthogonal transformation from the distance Gram matrix. Fit a quadratic height graph in a PCA frame through the root. With gradient $b$ and Hessian $H$, estimate $2\det(H)/(1+\|b\|^2)^2$. A fit requires at least five neighboring points and full design rank.
- **Hybrid regression.** Learn positive scale weights and a multiplicative calibration factor between 0.5 and 1.5 for each valid estimate. An auxiliary regression head handles roots without any usable estimate. `--no-geometric_prior` removes the curvature estimates and trains a direct regression head. It still sees the triangle features, determinant, derivative and metric indicator. The GCN and GAT baselines use pairwise messages alone.

## Sampling and evaluation

The generator draws a density uniformly in [50, 100] for each replicate and crosses it with every geometry in the split. Graph size is the integer part of area times density. Defaults are two replicates per split and 32 eligible roots per graph. Use `--density_range LOW HIGH`, `--sampling_density RHO` or `--N COUNT` to vary the design. Fixed counts can introduce a density shortcut when areas differ. The boundary filter applies to roots. It cannot guarantee that a patch avoids all boundary effects.

For spheres and Poincaré disks the training values of $|K|$ run from 0.25 to 2 in steps of 0.25. Validation uses 0.375 and 1.875, and test uses 0.625 and 1.625. The tube radius of the torus and the positive saddle coefficient take training values 0.7, 1 and 1.3, validation value 0.85 and test value 1.15. Euclidean disks and hyperboloids use independent samples of the same shape. Use `--families` to restrict the experiment. The GCN and GAT also accept `ball_ratios` and `e_radius` features (the latter needs `--rmax`), which require all-pairs shortest paths. The motif model requires normalized `nbr_distances`.

### Reference CPU run

The commands above use seed 11202022, 48 training graphs and 16 graphs each for validation and testing. All methods use the same 512 test roots. The checkpoint minimizes validation MSE in physical units. Values below are test RMSE in scalar-curvature units.

| Model | Overall | Disk (flat) | Hyperboloid | Poincaré | Saddle | Sphere | Torus |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rooted GCN | 1.8489 | 0.1903 | 0.7405 | 2.2923 | 1.3502 | 2.6269 | 0.7937 |
| Rooted GAT | 1.8421 | 0.5740 | 1.0595 | 2.2464 | 1.6064 | 2.4861 | 0.8127 |
| Higher-order, no explicit curvature estimate | 0.6850 | 0.5504 | 0.7019 | 0.4496 | 0.8973 | 0.7851 | 0.7186 |
| Geometry alone, equal weights | 0.1059 | 0.0000 | 0.1127 | 0.0273 | 0.2695 | 0.0268 | 0.0395 |
| Hybrid | 0.1028 | 0.0000 | 0.1061 | 0.0203 | 0.2662 | 0.0083 | 0.0383 |

This is one synthetic run with clean distances. Roots within a graph can overlap. The small difference between the two best methods is descriptive. Noisy observed edges or path-based approximations can substantially change the geometric estimates. Testing on new samples and parameter values within these families does not establish transfer to unseen surface families.
