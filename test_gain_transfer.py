import unittest

import numpy as np

from gain_control import effect
from gain_transfer import TEST, TRAIN, bands, fit, gates, moments, observations


class GainTests(unittest.TestCase):
    def test_age_boundaries(self):
        np.testing.assert_array_equal(bands(18)[::-1], [0, 1]+[2]*6+[3]*8+[4]*2)
        self.assertTrue(set(TRAIN).isdisjoint(TEST))

    def test_fitted_gain_and_latest(self):
        g = np.full((2, 24), .5)
        g[:, -1] = 1
        u = np.minimum(1, 1.1*g)
        p = np.ones_like(g)
        s = np.minimum(1, 1.2*g)
        gains = fit(moments(g, u, p, s))
        self.assertAlmostEqual(gains['match'], 1.1)
        self.assertAlmostEqual(gains['single'], 1.2)
        np.testing.assert_allclose(gains['banded'], 1.2)
        out = gates(g, u, p, gains)
        np.testing.assert_allclose(out['banded'], s)
        for gate in out.values():
            np.testing.assert_array_equal(gate[:, -1], 1.)
        bounded = fit(moments(g, .7*g, p, 2*g))
        self.assertEqual(bounded['match'], 1.)
        self.assertEqual(bounded['single'], 4/3)

    def test_paired_control(self):
        a = observations(10, 31400)
        b = observations(10, 31400, known=True)
        for (g, u, p, s), (d, v, q, t) in zip(a, b, strict=True):
            for x, y in ((u, v), (p, q), (s, t)):
                np.testing.assert_array_equal(x, y)
            for base in (g, d):
                self.assertLessEqual(base[:, :-1].max(), .75+1e-12)
                scaled = np.minimum(1., base*1.18)
                def risk(x):
                    return (1 + p*x*x - 2*s*x).mean()
                self.assertAlmostEqual(effect(base, p, s, 1.18), risk(scaled)-risk(base))
            np.testing.assert_allclose(g[:, -2], d[:, -2])
            self.assertFalse(np.allclose(g, d))


if __name__ == '__main__':
    unittest.main()
