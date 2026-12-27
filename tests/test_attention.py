import unittest

import numpy as np
import torch

from src.homp2d.attention import GraphAttention
from src.homp2d.attention_data import FAMILIES, deformed, radial_surface
from src.homp2d.benchmark_attention import statistics
from src.homp2d.whole import graph_tensors


class AttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        cls.ids, cls.d, cls.y = deformed("fit", 0, 128, 24)

    def test_constant_input_and_end_to_end_gradients(self):
        ids, d = graph_tensors(self.ids, self.d)
        for pair in (False, True):
            torch.manual_seed(53)
            net = GraphAttention(pair)
            seen = []
            hook = net.edge.register_forward_pre_hook(lambda m, args: seen.append(args[0]))
            pred = net(ids, d)
            hook.remove()
            self.assertEqual(pred.shape, (len(ids),))
            torch.testing.assert_close(seen[0][:, :, 0], torch.ones_like(d))
            torch.testing.assert_close(seen[0][:, :, 1], d / d.square().mean().sqrt())
            (pred - torch.as_tensor(self.y)).square().mean().backward()
            for name, p in net.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
                self.assertGreater(float(p.grad.abs().sum()), 0, name)

    def test_common_neighbors(self):
        ids = torch.tensor([[1, 2], [0, 2], [3, 1], [0, 2]])
        edge = torch.arange(16.).reshape(4, 2, 2)
        actual = GraphAttention.common_neighbors(ids, edge)
        expected = torch.zeros_like(actual)
        for i, row in enumerate(ids):
            for j, end in enumerate(row):
                for a, m in enumerate(row):
                    for b, other in enumerate(ids[end]):
                        if m == other:
                            expected[i, j] += edge[i, a] * edge[end, b] / 2
        torch.testing.assert_close(expected, actual)

    def test_relabel_rescale_and_query_subset(self):
        order = np.random.default_rng(425).permutation(len(self.ids))
        rev = np.argsort(order)
        for pair in (False, True):
            net = GraphAttention(pair).eval()
            y = net.predict(self.ids, self.d)
            y2 = net.predict(rev[self.ids[order, ::-1]], 2*self.d[order, ::-1])
            np.testing.assert_allclose(y[order], 4*y2, atol=2e-5, rtol=2e-5)
            np.testing.assert_array_equal(y[[3, 0]], net.predict(self.ids, self.d, [3, 0]))

    def test_independent_graphs(self):
        self.assertEqual(set(FAMILIES), {"quadratic", "wave", "sphere", "disk", "deformed"})
        other = deformed("selection", 0, 128, 24)
        self.assertFalse(np.array_equal(self.ids, other[0]))
        self.assertTrue(self.y.min() < 0 < self.y.max())

    def test_deformed_surface_supervision(self):
        # Numerical derivatives of a parametric patch, independent of the analytic labels.
        rng = np.random.default_rng(33)
        w = rng.normal(size=(5, 3))*3
        a = np.full(5, .08)
        phase = rng.uniform(0, 6.28, 5)
        p = rng.normal(size=(16, 3))
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        _, _, sphere = radial_surface(p, 1.8, w, a*0, phase)
        np.testing.assert_allclose(sphere, 2/1.8**2)
        _, _, target = radial_surface(p, 1.8, w, a, phase)
        for q, label in zip(p, target):
            u = np.cross(q, np.eye(3)[abs(q).argmin()])
            u /= np.linalg.norm(u)
            v = np.cross(q, u)
            h = 1.e-4

            def point(i, j):
                x = q + h*(i*u + j*v)
                x /= np.linalg.norm(x)
                return 1.8 * (1 + np.cos(w@x + phase)@a) * x

            dx = (point(1, 0)-point(-1, 0))/(2*h)
            dy = (point(0, 1)-point(0, -1))/(2*h)
            n = np.cross(dx, dy)
            jac = np.linalg.norm(n)
            n /= jac
            b11 = n@(point(1, 0)+point(-1, 0)-2*point(0, 0))/h**2
            b22 = n@(point(0, 1)+point(0, -1)-2*point(0, 0))/h**2
            b12 = n@(point(1, 1)+point(-1, -1)-point(-1, 1)-point(1, -1))/(4*h*h)
            self.assertAlmostEqual(2*(b11*b22-b12*b12)/jac**2, label, delta=2e-5)

    def test_rmse_includes_seed_variation(self):
        # Averaging these two predictors first would give a misleading zero RMSE.
        score = statistics([-1., 1.], [[1., 3.], [-3., -1.]])
        self.assertEqual(score["rmse"], 2.)
        self.assertEqual(score["negative_recall"], .5)
        self.assertEqual(score["positive_recall"], .5)


if __name__ == "__main__":
    unittest.main()
