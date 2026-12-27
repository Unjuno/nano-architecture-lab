import unittest

import numpy as np

import free_displacement as model
import curvature_clip
from test_slope_mixture import examples


class FreeDisplacementTest(unittest.TestCase):
    def test_direct_loss_and_filter(self):
        p, c, w, u, d, a, b = examples()
        p[0, :] = -12.
        gates = np.array([[2., 1., 2., .5], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        dest = np.zeros((4, 4), int)
        dest[:, 1] = [0, 0, 1, 0]
        dest[:, 2] = [1, 1, 1, 0]
        params = (5., 9., (1., .7, np.array([.2, .8])), np.ones(3))
        a = np.broadcast_to(a, (*p.shape, w.shape[-1])).copy()
        a[1] *= 3
        terms = (p, c, w, u, d, a, b, gates, np.array([-.1, -.1, .1, -.1]))
        records = [(1, None), (2, (dest, terms))]
        data = model.weighted_terms(records, *params)
        # Only the second block is free for pair 0, and the first for pair 1.
        mass = [w[0, 1]*a[:, 0, 1].sum(), w[1, 0]*a[0, 1, 0]]
        np.testing.assert_allclose(data[1, :, 1], mass)
        np.testing.assert_equal(data[[0, 2]], 0)
        np.testing.assert_allclose(data[1, :, 0], np.array(mass)*(.25*(9.-5.625)*.05)**2)

    def test_pooled_fractional_weights(self):
        data = np.array([[[.2, .1], [.1, .1]], [[1.2, .3], [.9, .3]]])
        np.testing.assert_allclose(model.estimates(data.sum(0)), [3.5, 2.5, 1.])
        np.testing.assert_allclose(model.bootstrap(data, 400)[:, 2], 1.)

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(curvature_clip.TEST))
        self.assertEqual(len(model.TEST), 4096)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None)
