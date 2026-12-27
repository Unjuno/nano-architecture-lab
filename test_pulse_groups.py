import unittest

import numpy as np

import pulse_groups as model
import strong_direction
from test_slope_mixture import examples


class PulseGroupsTest(unittest.TestCase):
    def test_direct_loss_and_filter(self):
        p, c, w, u, d, a, b = examples()
        p[0, :] = -12.
        gates = np.array([[2., 1., 2., .5], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        dest = np.zeros((4, 4), int)
        dest[:, 1] = [0, 0, 1, 0]
        dest[:, 2] = [1, 1, 1, 0]
        terms = (p, c, w, u, d, a, b, gates, np.array([-.1, -.1, .1, -.1]))
        params = (5., 9., (1., .7, np.array([.2, .8])), np.ones(3))
        data = model.totals([(1, None), (2, (dest, terms))], *params)
        x, y = [np.clip(u+t*d, 0., 2.) for t in (5.625, 9.)]

        def loss(r):
            return (w*(a*(x+r*(y-x))-b)**2).sum(-1)

        expected = ((p < -11)*(loss(.75)-loss(1.))).sum(0)
        np.testing.assert_allclose(data[1, :, 0], expected[:2], atol=1e-13)
        np.testing.assert_equal(data[1, :, 1], [2, 1])
        np.testing.assert_equal(data[[0, 2]], 0)
        terms[-1][0] = 0.
        with self.assertRaisesRegex(ValueError, 'falling'):
            model.totals([(1, (dest, terms))], *params)

    def test_paired_pooled_bootstrap(self):
        data = np.array([[[2., 1.], [1., 1.]], [[12., 3.], [9., 3.]]])
        np.testing.assert_equal(model.estimates(data.sum(0)), [3.5, 2.5, 1.])
        ci = model.bootstrap(data, 501)
        np.testing.assert_equal(ci[:, 2], [1., 1.])
        np.testing.assert_equal(ci[:, 0], [2., 4.])
        with self.assertRaisesRegex(ValueError, 'empty'):
            model.estimates(np.zeros((2, 2)))

    def test_seeds(self):
        self.assertGreater(min(model.TEST), max(strong_direction.TEST))
        self.assertEqual(len(model.TEST), 4096)
