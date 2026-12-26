import unittest

import numpy as np

from dual_rank import trial as previous
from gain_interval import MAX_X, combine, feasible, segment, trial, value
from tier_gain import gains


class IntervalTests(unittest.TestCase):
    def test_saturation_matches_direct_risk(self):
        g = np.array([[.9, .95, 1.], [.9, .5, 1.]])
        p = np.ones_like(g)
        s = np.array([[.97, .91, 1.], [.4, .8, 1.]])
        part = segment(g, p, s, np.array([True, False]))
        self.assertEqual(len(part[1]), 2)
        allowed = feasible(part, .0003)
        for x in np.linspace(0., MAX_X, 101):
            up = g.copy()
            up[0] = np.minimum(1., (1+x)*g[0])
            delta = ((up-s)**2-(g-s)**2).mean()
            self.assertAlmostEqual(value(part, x), delta)
            self.assertEqual(any(lo <= x <= hi for lo, hi in allowed), delta <= .0003)
            self.assertAlmostEqual(value(combine([part, part]), x), delta)

    def test_constant_and_quadratic(self):
        empty = np.empty((0, 4))
        zero = np.zeros(3), empty, 0.
        self.assertEqual(feasible(zero, 0), [(0., MAX_X)])
        self.assertEqual(feasible(zero, -.1), [])
        part = np.array([0., -.15, 1.]), empty, 0.
        np.testing.assert_allclose(feasible(part, -.005), [(.05, .1)])

    def test_endpoint_matches_previous(self):
        for dim in (10, 12, 15):
            ref = previous(dim, 33500, (20,), (.01,), .1, 8)[1, 0, 0]
            part = trial(dim, 33500, .1, 8)
            self.assertAlmostEqual(value(part, MAX_X), ref[2])
            self.assertAlmostEqual(part[2], ref[2]-ref[4])

    def test_tiers(self):
        levels = np.square([[.03, .03, .03, .02], [.009, .01, .02, .04]])
        result = gains(levels)
        np.testing.assert_allclose(result['tier'], [1, 1.04, 1.13, 1])
        np.testing.assert_allclose(result['uniform'], [1, 1.13, 1.13, 1])
        np.testing.assert_allclose(result['strict'], [1, 1, 1.13, 1])


if __name__ == '__main__':
    unittest.main()
