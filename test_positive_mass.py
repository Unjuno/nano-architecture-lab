import unittest

import numpy as np

import positive_mass as model
import free_mass
from test_slope_mixture import examples


class PositiveMassTest(unittest.TestCase):
    def test_direct_loss_and_filter(self):
        p, c, w, u, d, a, b = examples()
        p[0, :] = -12.
        gates = np.array([[2., 1., 2., .5], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        dest = np.zeros((4, 4), int)
        dest[:, 1] = [0, 0, 1, 0]
        dest[:, 2] = [1, 1, 1, 0]
        params = (5., 9., (1., .7, np.array([.2, .8])), np.ones(3))
        a = np.ones((*p.shape, w.shape[-1]))
        a[1, 0, 1] = 0.
        terms = (p, c, w, u, d, a, b, gates, np.array([-.1, -.1, .1, -.1]))
        records = [(1, None), (2, (dest, terms))]
        data = model.row_terms(records, *params)
        np.testing.assert_allclose(data[1, 0], [.75, 1., 2.])
        np.testing.assert_allclose(data[1, 1], [.8, 1., 1.])
        np.testing.assert_equal(data[[0, 2]], 0)
        d[0] = [-.15, .15]
        np.testing.assert_equal(model.row_terms(records, *params)[1, 0], [0., 0., 2.])

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(free_mass.TEST))
        self.assertEqual(len(model.TEST), 4096)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None)
