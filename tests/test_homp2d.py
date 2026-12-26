import unittest
from pathlib import Path

import numpy as np
import torch

from src.homp2d import surfaces
from src.homp2d.model import SurfaceHOMP


class SurfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        cls.net = SurfaceHOMP()
        cls.roots = np.arange(24)

        def collect(tag, neighbors, lengths, truth, roots):
            cls.ids = neighbors
            cls.lengths = lengths

        surfaces.field_case(1, collect)
        cls.pred = cls.net.predict(cls.ids, cls.lengths, cls.roots)

    def test_selected_on_archived_ellipsoid(self):
        self.assertEqual(self.net.seed, 53)
        with np.load(Path(surfaces.__file__).with_name("reference.npz")) as ref:
            np.testing.assert_allclose(self.pred, ref["F"][1, :, 2], rtol=3e-5, atol=3e-5)

    def test_scale_and_relabel(self):
        order = np.random.default_rng(11).permutation(len(self.ids))
        inverse = order.argsort()
        pred = self.net.predict(inverse[self.ids[order, ::-1]],
                                2 * self.lengths[order, ::-1], inverse[self.roots])
        np.testing.assert_allclose(self.pred, 4 * pred, rtol=3e-5, atol=3e-5)

    def test_invalid_graph(self):
        with self.assertRaises(ValueError):
            self.net.predict(self.ids[:, :32], self.lengths[:, :32])
        bad = self.ids.copy()
        bad[0, 0] = bad[0, 1]
        with self.assertRaises(ValueError):
            self.net.predict(bad, self.lengths)
