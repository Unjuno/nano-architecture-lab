import unittest

import numpy as np

import curvature_clip as model
import curvature_replication
from test_slope_mixture import examples


class CurvatureClipTest(unittest.TestCase):
    def test_direct_loss_and_filter(self):
        p, c, w, u, d, a, b = examples()
        p[0, :] = -12.
        gates = np.array([[2., 1., 2., .5], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        dest = np.zeros((4, 4), int)
        dest[:, 1] = [0, 0, 1, 0]
        dest[:, 2] = [1, 1, 1, 0]
        terms = (p, c, w, u, d, a, b, gates, np.array([-.1, -.1, .1, -.1]))
        params = (5., 9., (1., .7, np.array([.2, .8])), np.ones(3))
        parts = model.split_terms([(1, None), (2, (dest, terms))], *params)
        x, y = [np.clip(u+v*d, 0., 2.) for v in (5.625, 9.)]
        delta = w*a*((y-x)*.25)**2
        for name, mask in [('free', [[0, 1], [1, 0]]), ('clipped', [[1, 0], [0, 1]])]:
            expected = ((p[:, :2] < -11)*(delta[:, :2]*mask).sum(-1)).sum(0)
            np.testing.assert_allclose(parts[name][1, :, 0], expected)
        for part in parts.values():
            np.testing.assert_equal(part[1, :, 1], [2, 1])
            np.testing.assert_equal(part[[0, 2]], 0)
        np.testing.assert_allclose(parts['contrast'][..., 0],
                                   parts['free'][..., 0]-parts['clipped'][..., 0])

    def test_exact_bound_is_free(self):
        p, c, w, u, d, a, b = examples()
        p[:] = -12.
        d[:] = .125
        d[:, 0] = -.125
        dest = np.zeros((4, 4), int)
        dest[:, 2] = 1
        terms = (p, c, w, u, d, a, b, np.ones((3, 4)), -np.ones(4))
        parts = model.split_terms([(1, (dest, terms))], 5., 8.,
                                  (1., .7, np.array([.2, .8])), np.ones(3))
        np.testing.assert_equal(parts['clipped'][0, 1], [0., 8])
        self.assertGreater(parts['free'][0, 1, 0], 0.)

    def test_fixed_sample(self):
        self.assertGreater(min(model.TEST), max(curvature_replication.TEST))
        self.assertEqual(len(model.TEST), 4096)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None)
