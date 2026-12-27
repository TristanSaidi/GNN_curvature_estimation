import unittest

import numpy as np
import torch

from src.homp2d.train_whole import FOLDS, dataset
from src.homp2d.whole import DEFAULT, WholeHOMP, graph_tensors


class WholeGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)
        rng = np.random.default_rng(53)
        points = rng.normal(size=(32, 3))
        distances = np.linalg.norm(points[:, None] - points, axis=-1)
        cls.ids = distances.argsort(axis=1)[:, 1:13]
        cls.d = np.take_along_axis(distances, cls.ids, axis=1)

    def test_triangles_sum_only_observed_directed_paths(self):
        ids = torch.tensor([[1, 2], [0, 2], [3, 1], [0, 2]])
        edges = torch.arange(16.).reshape(4, 2, 2).requires_grad_()
        actual = WholeHOMP.triangles(ids, edges)
        expected = torch.zeros_like(actual)
        for i, neighbors in enumerate(ids):
            for j, end in enumerate(neighbors):
                for k, middle in enumerate(neighbors):
                    for l, target in enumerate(ids[middle]):
                        if target == end:
                            expected[i, j] += edges[i, k] * edges[middle, l] / 2
        torch.testing.assert_close(actual, expected)

    def test_all_nodes_all_edges_and_one_backward_pass(self):
        torch.manual_seed(1)
        net = WholeHOMP()
        inputs = []
        hook = net.edge.register_forward_pre_hook(lambda module, args: inputs.append(args[0].detach()))
        ids, d = graph_tensors(self.ids, self.d)
        pred = net(ids, d)
        hook.remove()
        self.assertEqual(pred.shape, (len(ids),))
        self.assertEqual(len(inputs), 1)
        torch.testing.assert_close(inputs[0][..., 0], torch.ones_like(d))
        torch.testing.assert_close(inputs[0][..., 1], d / d.square().mean().sqrt())
        (pred - torch.linspace(-1, 1, len(ids))).square().mean().backward()
        for name, parameter in net.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(parameter.grad.abs().sum().item(), 0, name)

    def test_relabel_scale_and_subset_after_full_pass(self):
        net = WholeHOMP.load()
        pred = net.predict(self.ids, self.d)
        roots = np.array([0, 8, 21])
        np.testing.assert_array_equal(pred[roots], net.predict(self.ids, self.d, roots))
        order = np.random.default_rng(4).permutation(len(self.d))
        inverse = order.argsort()
        new = net.predict(inverse[self.ids[order, ::-1]], self.d[order, ::-1] * 2)
        np.testing.assert_allclose(pred[order], 4 * new, atol=2e-5, rtol=2e-5)

    def test_training_and_selection_never_use_tori(self):
        for fold, families in FOLDS.items():
            self.assertNotIn("torus", families)
            self.assertNotIn(fold, families)
            if fold == "all":
                self.assertEqual(set(families), {"quadratic", "wave"})
            saved = torch.load(DEFAULT.parent / f"{fold}_53.pt", map_location="cpu", weights_only=True)
            self.assertEqual(saved["families"], families)
            self.assertEqual(saved["chosen"], min(saved["history"], key=lambda h: h[2])[0])
            fit = dataset(fold, "fit", 1, 300)
            val = dataset(fold, "selection", 1, 300)
            for batch in (fit, val):
                self.assertEqual(tuple(g[0] for g in batch), families)
                for _, ids, d, truth in batch:
                    self.assertEqual(ids.shape, d.shape)
                    self.assertEqual(len(ids), len(truth))
                    self.assertTrue(torch.isfinite(truth).all())
            for train_graph, val_graph in zip(fit, val):
                self.assertFalse(torch.equal(train_graph[1][:, 0], val_graph[1][:, 0]))

    def test_invalid_edges(self):
        ids = self.ids.copy()
        ids[0, 1] = ids[0, 0]
        with self.assertRaises(ValueError):
            graph_tensors(ids, self.d)
        with self.assertRaises(ValueError):
            graph_tensors(self.ids, -self.d)


if __name__ == "__main__":
    unittest.main()
