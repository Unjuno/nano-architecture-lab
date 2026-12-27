import unittest

import numpy as np

import free_mass as model
import free_displacement
from test_slope_mixture import examples


class FreeMassTest(unittest.TestCase):
    def test_direct_loss_and_filter(self):
        p, c, w, u, d, a, b = examples()
        p[0, :] = -12.
        gates = np.array([[2., 1., 2., .5], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        dest = np.zeros((4, 4), int)
        dest[:, 1] = [0, 0, 1, 0]
        dest[:, 2] = [1, 1, 1, 0]
        params = (5., 9., (1., .7, np.array([.2, .8])), np.ones(3))
        d[0] = [-.15, .15]
        terms = (p, c, w, u, d, a, b, gates, np.array([-.1, -.1, .1, -.1]))
        data = model.collect_terms([(1, None), (2, (dest, terms))], *params)
        np.testing.assert_equal(data[1, 0], [0., 0., 2.])
        self.assertGreater(data[1, 1, 1], 0.)
        np.testing.assert_equal(data[1, 1, 2], 1.)
        np.testing.assert_equal(data[[0, 2]], 0)

    def test_pooled_decomposition(self):
        data = np.array([[[4., 2., 1.], [1., 1., 1.]],
                         [[8., 2., 3.], [1., 1., 3.]]])
        values = model.estimates(data.sum(0))
        np.testing.assert_allclose(values, [1., .5, .5, 2., 1., 1.5, 2.5])
        lo, hi = model.bootstrap(data, 400)
        np.testing.assert_allclose([lo[2], hi[2]], [1/3, 1.])
        with self.assertRaisesRegex(ValueError, 'empty'):
            model.estimates(np.zeros((2, 3)))

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(free_displacement.TEST))
        self.assertEqual(len(model.TEST), 4096)
