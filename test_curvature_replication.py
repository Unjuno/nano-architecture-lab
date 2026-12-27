import unittest

import numpy as np

import curvature_replication as model
import pulse_curvature
from test_slope_mixture import examples


class CurvatureReplicationTest(unittest.TestCase):
    def test_direct_loss_and_filter(self):
        p, c, w, u, d, a, b = examples()
        p[0, :] = -12.
        gates = np.array([[2., 1., 2., .5], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        dest = np.zeros((4, 4), int)
        dest[:, 1] = [0, 0, 1, 0]
        dest[:, 2] = [1, 1, 1, 0]
        terms = (p, c, w, u, d, a, b, gates, np.array([-.1, -.1, .1, -.1]))
        params = (5., 9., (1., .7, np.array([.2, .8])), np.ones(3))
        data = model.totals([(1, None), (2, (dest, terms))], *params, with_curve=True)
        direct = model.direct_quadratic([(1, None), (2, (dest, terms))], *params)
        np.testing.assert_allclose(direct, data[..., 2], atol=1e-15)
        self.assertTrue((direct[1] > 0).all())

    def test_fixed_sample(self):
        self.assertGreater(min(model.TEST), max(pulse_curvature.TEST))
        self.assertEqual(len(model.TEST), 8192)
        for size in (4096, 8191, 8193):
            with self.assertRaisesRegex(ValueError, '8192'):
                model.experiment(None, [(size, None)], 5., high=9., policy=None,
                                 thresholds=None)
