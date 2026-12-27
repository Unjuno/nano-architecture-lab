import unittest

import numpy as np

import strong_direction as model
import tie_gate
from test_slope_mixture import examples


class StrongDirectionTest(unittest.TestCase):
    def setUp(self):
        self.dest = np.zeros((4, 4), int)
        self.dest[:, 1] = [0, 1, 0, 1]
        self.gates = np.array([[2., 2., 1., .5], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        self.terms = (*examples(), self.gates, np.array([-.1, .1, 0., -.1]))
        self.terms[0][0, :] = -12.
        self.params = (5., 9., (1., .7, np.array([.2, .8])), np.ones(3))

    def test_direct_split_and_threshold(self):
        p, c, w, u, d, a, b, gates, change = self.terms
        x, y = [np.clip(u+t*d, 0., 2.) for t in (5.625, 9.)]

        def loss(r):
            z = x+r*(y-x)
            return (w*(a*z-b)**2).sum(-1)

        selected = (p < -11) & (gates[0] > 1)
        delta = (selected*(loss(.75)-loss(1.))).mean(0)
        values = model.compare(self.dest, self.terms, *self.params)
        m = dict(zip(model.METRICS, values.T, strict=True))
        for direction, label in enumerate(('decrease', 'increase')):
            mask = self.dest[:, 1] == direction
            np.testing.assert_allclose(m[label], delta*mask, atol=1e-13)
            np.testing.assert_equal(m['strong_'+label], selected.mean(0)*mask)
        np.testing.assert_allclose(m['total'], m['increase']+m['decrease'])
        np.testing.assert_equal(m['direction_mismatch'], [0, 0, 1, 1])

    def test_invalid_labels_and_change(self):
        self.dest[0, 1] = 2
        with self.assertRaisesRegex(ValueError, 'direction'):
            model.compare(self.dest, self.terms, *self.params)
        self.dest[0, 1] = 0
        self.terms[-1][1] = np.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            model.compare(self.dest, self.terms, *self.params)

    def test_seed_split(self):
        self.assertGreater(min(model.TEST), max(tie_gate.TEST))
        self.assertEqual(len(model.TEST), 4096)
