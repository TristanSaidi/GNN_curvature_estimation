import unittest

import numpy as np
import torch
from scipy.spatial.distance import cdist

from src.homp2d.radius import RADII, RadiusHOMP, neighborhoods
from src.homp2d.whole import WholeHOMP, graph_tensors


class RadiusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        xyz = np.random.default_rng(114).normal(0, .48, (90, 3))
        cls.d = cdist(xyz, xyz)
        cls.ids = np.broadcast_to(np.arange(len(xyz)), cls.d.shape)
        cls.levels = neighborhoods(cls.ids, cls.d, RADII["multi"])

    def test_exact_nested_edges_and_isolates(self):
        x = np.array([[0.], [.5], [1.], [1.9], [4.]])
        d = cdist(x, x)
        ids = np.broadcast_to(np.arange(len(x)), d.shape)
        radii = (.1, .5, 1.)
        levels = neighborhoods(ids, d, radii)
        for level, r in zip(levels, radii):
            expected = (d > 0) & (d <= r)
            seen = np.zeros_like(expected)
            seen[level.src.numpy(), level.dst.numpy()] = True
            np.testing.assert_array_equal(seen, expected)
            np.testing.assert_array_equal(level.degree.numpy(), expected.sum(1))
        # No edges at the smallest scale and one completely isolated vertex.
        model = RadiusHOMP(radii)
        for e in levels:
            self.assertEqual(model.messages(e)[-1].abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(model(levels)).all())

    def test_malformed_inputs(self):
        for radii in ((), (0.,), (.5, .5), (1., .7), (np.inf,)):
            with self.assertRaises(ValueError):
                RadiusHOMP(radii)
        with self.assertRaises(ValueError):
            neighborhoods(np.array([[1, 1], [0, 0]]), np.ones((2, 2)), (1.,))
        with self.assertRaises(ValueError):
            neighborhoods(self.ids, self.d, (1.e-8,))

    def test_fixed_degree_reduces_to_previous_homp(self):
        order = self.d.argsort(1)[:, 1:25]
        d = np.take_along_axis(self.d, order, 1)
        levels = neighborhoods(order, d, (4.,))
        ref = WholeHOMP().eval()
        single = RadiusHOMP((4.,)).eval()
        single.load_state_dict(ref.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(single(levels), ref(*graph_tensors(order, d)), atol=1e-5, rtol=1e-5)

    def test_equal_initial_predictions_and_constant_inputs(self):
        torch.manual_seed(53)
        single = RadiusHOMP(RADII["single"]).eval()
        torch.manual_seed(53)
        multi = RadiusHOMP().eval()
        seen = []
        hook = multi.edge.register_forward_pre_hook(lambda m, args: seen.append(args[0]))
        with torch.no_grad():
            torch.testing.assert_close(multi(self.levels), single(self.levels[-1:]), rtol=0, atol=0)
        hook.remove()
        self.assertEqual(len(seen), 3)
        for item, edges in zip(seen, (self.levels[-1], *self.levels[:-1])):
            d = edges.lengths
            torch.testing.assert_close(item[:, 0], torch.ones_like(d))
            torch.testing.assert_close(item[:, 1], d / d.square().mean().sqrt())

    def test_fusion_backward_and_rescale(self):
        torch.manual_seed(71)
        model = RadiusHOMP()
        truth = torch.linspace(-1., 1., len(self.d))
        (model(self.levels)-truth).square().mean().backward()
        self.assertTrue((model.gains.grad.abs().sum(1) > 0).all())
        for name, par in model.named_parameters():
            self.assertIsNotNone(par.grad, name)
            self.assertTrue(torch.isfinite(par.grad).all(), name)
        model.eval()
        with torch.no_grad():
            model.gains[0].fill_(.4)
            model.gains[1].fill_(-.2)
            a, b, c = [model.messages(e) for e in self.levels]
            torch.testing.assert_close(model.fuse(self.levels), c + .4*a - .2*b)
        y = model.predict(self.ids, self.d)
        order = np.random.default_rng(3).permutation(len(y))
        scaled = RadiusHOMP([2*r for r in model.radii]).eval()
        scaled.load_state_dict(model.state_dict())
        pred = scaled.predict(self.ids, 2*self.d[np.ix_(order, order)])
        np.testing.assert_allclose(4*pred, y[order], atol=2e-5, rtol=2e-5)

    def test_pooled_rmse_and_seed_pairing(self):
        from src.homp2d.benchmark_radius import summarize

        y = np.tile(np.array([-1., 1.]), (6, 1))
        sample = dict(cohort=np.repeat(["original", "fresh"], 3),
                      condition=np.tile(["uniform", "noise", "wave"], 2),
                      truth=y, knn=np.stack((y + .1, y + .1)),
                      single=np.stack((y + .5, y - .5)),
                      multi=np.stack((y + 1., y)))
        result = summarize(sample)
        for split in ("original", "fresh"):
            self.assertEqual(result[split]["all"]["wins_by_seed"], [0, 3])
            self.assertAlmostEqual(result[split]["all"]["multi"]["rmse"], np.sqrt(.5))
            self.assertEqual(result[split]["noise"]["multi"]["negative_recall"], .5)

    def test_baseline_scoring(self):
        from src.homp2d.compare_radius import score

        y = np.array([[1., -1.], [2., -2.]])
        pred = np.stack((y + 1., y - 1.))
        self.assertEqual(score(y, pred), 1.)
        with self.assertRaises(ValueError):
            score(y, pred[:, :1])
        pred[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            score(y, pred)

    def test_fresh_graph_protocol(self):
        from src.homp2d.benchmark_radius import graphs
        from src.homp2d.benchmark_attention import RADII as original

        group = [item for item in graphs() if item[0] == "fresh"]
        self.assertEqual(len(group), 9)
        self.assertTrue(set(original).isdisjoint({item[3] for item in group}))
        for a, b, c in zip(group[::3], group[1::3], group[2::3]):
            self.assertEqual([g[1] for g in (a, b, c)], ["uniform", "noise", "wave"])
            np.testing.assert_array_equal(a[-1], b[-1])
            self.assertFalse(np.array_equal(a[-2], b[-2]))
            self.assertFalse(np.array_equal(a[-1], c[-1]))


if __name__ == "__main__":
    unittest.main()
