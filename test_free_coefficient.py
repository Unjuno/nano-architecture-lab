import unittest

import numpy as np

import free_coefficient as model
import positive_mass
from test_slope_mixture import examples


class FreeCoefficientTest(unittest.TestCase):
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
        d[1] = [.05, .05]
        a[0, 1] = [2., 0.]
        data = model.row_terms(records, *params, with_weight=True)
        np.testing.assert_allclose(data[1, 0], [.75, 1., 2., .75])
        np.testing.assert_allclose(data[1, 1], [1.6, 1., 1., 1.])
        np.testing.assert_equal(data[[0, 2]], 0)

    def test_pooled_effects(self):
        data = np.array([[[2., 1., 1., .5], [1., 1., 1., .5]],
                         [[4., 2., 3., 1.5], [1., 3., 3., .5]]])
        v = model.estimates(data.sum(0))
        np.testing.assert_allclose(v[:6], [3., 2., 1., 2/3, .25, 2/3-.25])
        np.testing.assert_allclose(v[6]+v[7], v[8])
        np.testing.assert_allclose(v[8], 1.5)
        with self.assertRaisesRegex(ValueError, 'empty'):
            model.estimates(np.zeros((2, 4)))

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(positive_mass.TEST))
        self.assertEqual(len(model.TEST), 4096)
