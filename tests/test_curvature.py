import numpy as np
import pytest
import torch
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from generate_data import (
    create_euclidean_dataset,
    create_paraboloid_dataset,
    create_poincare_dataset,
    create_sphere_dataset,
    generate,
)
from src.datasets.dataset import load_graph, make_patch
from src.graphs import symmetric_graph
from src.manifold import PoincareDisk, Sphere
from src.models.gnn import CurvatureGNN, physical_prediction
from src.trainers.gnn_trainer import evaluate


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(11)
    np.random.seed(11)


def disk(tmp_path):
    path = tmp_path / "disk.pt"
    create_poincare_dataset(700, None, -1.0, 32, None, 2.0, path=path)
    return load_graph(path)


def get_patch(record, i=0, **kwargs):
    g = record["graph"]
    adj = symmetric_graph(g.edge_index, g.edge_attr, g.num_nodes)
    return make_patch(record, adj, i, **kwargs)


def test_reciprocal_edges():
    edges = torch.tensor([[0, 1, 1], [1, 0, 2]])
    length = torch.tensor([[0.7], [0.7], [0.4]])
    adj = symmetric_graph(edges, length, 3)
    np.testing.assert_allclose(adj.toarray(), [[0, 0.7, 0], [0.7, 0, 0.4], [0, 0.4, 0]])
    assert torch.equal(edges, torch.tensor([[0, 1, 1], [1, 0, 2]]))


def test_poincare_and_sphere_lengths():
    K = -1.7
    g, x = create_poincare_dataset(250, None, K, 10, None, 2.0)
    assert g.y.shape == (250, 1) and torch.allclose(g.y, torch.full_like(g.y, 2 * K))
    for (i, j), length in zip(g.edge_index.T[:100], g.edge_attr[:100]):
        assert length.item() == pytest.approx(PoincareDisk.Rdist(x[i], x[j], K), abs=1.0e-12)
    sphere, x = create_sphere_dataset(2.0, 250, None, 10, None)
    assert (sphere.y == 0.5).all()
    for (i, j), length in zip(sphere.edge_index.T[:100], sphere.edge_attr[:100]):
        assert length.item() == pytest.approx(2 * Sphere.Rdist(2, x[i] / 2, x[j] / 2))


def test_saddle_label_for_unequal_coefficients():
    g, x = create_paraboloid_dataset(250, 12, None, 2, -0.7)
    assert len(x) == 250
    expected = -11.2 / (1 + 16 * x[:, 0] ** 2 + 1.96 * x[:, 1] ** 2) ** 2
    np.testing.assert_allclose(g.y[:, 0], expected)


@pytest.mark.parametrize("kind", ["gcn", "gat", "motif"])
def test_scaling_and_batched_root(tmp_path, kind):
    rec = disk(tmp_path)
    a = get_patch(rec, 23, degree_features=True)
    g = rec["graph"]
    s = 3.0
    g.edge_attr *= s
    g.x *= s
    g.radius *= s
    g.y /= s * s
    b = get_patch(rec, 23, degree_features=True)
    assert a.root_mask.sum() == 1
    assert a.x[a.root_mask, -2].item() == 1
    assert a.x[a.root_mask, -3].item() == pytest.approx(1.0)
    for key in ("x", "edge_length", "edge_attr", "y", "triangle", "quad", "prior"):
        torch.testing.assert_close(a[key], b[key], atol=1.0e-6, rtol=1.0e-5)
    assert a.y.item() == pytest.approx(-2 * a.scale.item() ** 2)
    data = Batch.from_data_list([a, b])
    model = CurvatureGNN(a.num_node_features, architecture=kind).eval()
    pred = physical_prediction(model(data), data)
    torch.testing.assert_close(pred[0], s * s * pred[1], atol=1.0e-5, rtol=1.0e-5)
    torch.testing.assert_close(physical_prediction(data.y, data), data.scalar)
    assert torch.equal(data.batch[data.root_mask], torch.arange(2))


def test_priors_intrinsic_chord_and_flat(tmp_path):
    rec = disk(tmp_path)
    p = get_patch(rec, 1)
    assert (p.motif_mask.sum(-1) > 0).all()
    assert torch.median(p.prior / (p.scale**2)).item() == pytest.approx(-2, abs=0.1)
    path = tmp_path / "sphere.pt"
    create_sphere_dataset(1.0, 4000, None, 32, None, path=path, metric="chord")
    p = get_patch(load_graph(path))
    assert torch.median(p.prior / (p.scale**2)).item() == pytest.approx(2, abs=0.1)
    create_euclidean_dataset(500, None, 2, 1.0, 32, None, path=path)
    p = get_patch(load_graph(path))
    assert torch.max(torch.abs(p.prior)) < 1.0e-8


def test_point_relabeling(tmp_path):
    rec = disk(tmp_path)
    g = rec["graph"]
    a = get_patch(rec, 25)
    perm = torch.randperm(g.num_nodes)
    for attr in ("x", "radius", "y", "interior"):
        g[attr] = g[attr][perm]
    g.edge_index = torch.argsort(perm)[g.edge_index]
    b = get_patch(rec, torch.argsort(perm)[25].item())
    model = CurvatureGNN(a.num_node_features).eval()
    out = model(Batch.from_data_list([a, b]))
    torch.testing.assert_close(out[0], out[1])
    torch.testing.assert_close(a.triangle, b.triangle)


def test_missing_cliques_and_no_label_leakage(tmp_path):
    rec = disk(tmp_path)
    p = get_patch(rec)
    rec["graph"].y[:] = 999.0
    q = get_patch(rec)
    assert p.y != q.y
    data = Batch.from_data_list([p, q])
    model = CurvatureGNN(p.num_node_features).eval()
    y = model(data)
    torch.testing.assert_close(y[0], y[1])
    data.prior_mask.zero_()
    data.motif_mask.zero_()
    assert torch.isfinite(model(data)).all()


@pytest.mark.parametrize("kind", ["gcn", "gat", "motif"])
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_gradients_and_shape(tmp_path, kind, task):
    rec = disk(tmp_path)
    patches = [get_patch(rec, i, task=task) for i in range(4)]
    data = Batch.from_data_list(patches)
    model = CurvatureGNN(data.num_node_features, architecture=kind, task=task)
    out = model(data)
    if task == "regression":
        assert out.shape == data.y.shape == (4,)
        loss = torch.nn.functional.mse_loss(out, data.y)
    else:
        assert out.shape == (4, 3) and data.y.dtype == torch.long
        loss = torch.nn.functional.cross_entropy(out, data.y)
    loss.backward()
    assert torch.isfinite(loss)
    if kind == "gat":
        assert model.encoder.layers[0].lin_edge.weight.grad.abs().sum() > 0
    if kind == "motif":
        assert model.motifs.triangle[0].weight.grad.abs().sum() > 0


def test_classification_full_epoch_accuracy(tmp_path):
    rec = disk(tmp_path)
    patches = [get_patch(rec, i, task="classification") for i in range(5)]
    patches[-1].y.fill_(2)
    model = CurvatureGNN(patches[0].num_node_features, architecture="gcn", task="classification")
    for param in model.parameters():
        param.data.zero_()
    stats = evaluate(model, DataLoader(patches, batch_size=2), "cpu")
    assert stats["model"]["all"]["accuracy"] == 0.8


def test_generator_splits_and_paired_density(tmp_path):
    generate(
        tmp_path,
        families=["poincare", "sphere"],
        repeats=2,
        seed=1,
        density_range=(12.0, 20.0),
        sampling_density=None,
        N=None,
        k=8,
        features_max_k=8,
        epsilon=None,
    )
    labels = {}
    for split in ["train", "val", "test"]:
        gs = [load_graph(p)["graph"] for p in (tmp_path / split).glob("*.pt")]
        labels[split] = {round(g.y[0].item(), 4) for g in gs}
    assert not labels["train"] & (labels["val"] | labels["test"])
    assert not labels["val"] & labels["test"]
    densities = []
    for rep in (0, 1):
        disk_graph = load_graph(tmp_path / f"train/poincare_00_0{rep}.pt")["graph"]
        sphere = load_graph(tmp_path / f"train/sphere_01_0{rep}.pt")["graph"]
        rho = disk_graph.num_nodes / PoincareDisk.area(2.0, -0.25)
        assert abs(sphere.num_nodes / Sphere.S2_area(2.0) - rho) < 0.1
        densities.append(rho)
    assert densities[0] != densities[1]


def test_analytic_ablation_does_not_read_curvature_estimates(tmp_path):
    p = get_patch(disk(tmp_path))
    data = Batch.from_data_list([p])
    model = CurvatureGNN(data.num_node_features, geometric_prior=False).eval()
    before = model(data)
    data.prior.fill_(100)
    data.prior_mask.zero_()
    torch.testing.assert_close(before, model(data))


@pytest.mark.parametrize("features", ["e_radius", "ball_ratios"])
def test_other_feature_modes(features, tmp_path):
    path = tmp_path / "flat.pt"
    g, _ = create_euclidean_dataset(
        80, None, 2, 1.0, 10, 0.8, path=path, features_max_k=8, features=features, rmax=0.7
    )
    patch = get_patch(load_graph(path), scales=())
    assert torch.isfinite(patch.x).all()
    torch.testing.assert_close(patch.x[patch.root_mask, :-1], g.x[[0]].float())


def test_no_self_loops_in_sphere_radius_graph():
    g, _ = create_sphere_dataset(1.0, 32, None, 8, 4.0)
    assert g.num_edges == 32 * 31
    assert not (g.edge_index[0] == g.edge_index[1]).any()


def test_checkpoint_and_predictions(tmp_path):
    from predict import predict_edges, predict_graph
    from src.trainers.gnn_trainer import GNNTrainer

    root = tmp_path / "graphs"
    generate(
        root,
        families=["euclidean", "saddle"],
        repeats=1,
        seed=17,
        density_range=(12.0, 20.0),
        sampling_density=None,
        N=64,
        k=12,
        features_max_k=8,
        epsilon=None,
    )
    trainer = GNNTrainer(
        root,
        tmp_path / "results",
        "test",
        "motif",
        "regression",
        1,
        True,
        "affinity",
        False,
        8,
        2,
        0.1,
        3,
        0.001,
        "cpu",
        4,
        (6, 12),
        5,
        True,
        4,
    )
    result = trainer.train(2)
    assert result["test"]["model"]["all"]["n"] == 8
    path = next((root / "test").glob("saddle*.pt"))
    coords, target, pred = predict_graph(trainer.checkpoint, path, batch_size=7)
    assert len(coords) == len(target) == len(pred) == 64 and np.isfinite(pred).all()
    torch.testing.assert_close(torch.tensor(target), load_graph(path)["graph"].y[:, 0])
    _, _, other = predict_graph(trainer.checkpoint, path, batch_size=13)
    np.testing.assert_allclose(pred, other, atol=1.0e-5)

    g = load_graph(path)["graph"]
    blind = predict_edges(
        trainer.checkpoint, g.edge_index, g.edge_attr, g.num_nodes, metric="chord"
    )
    np.testing.assert_allclose(pred, blind, atol=1.0e-5)
