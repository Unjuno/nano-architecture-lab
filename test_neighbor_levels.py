import unittest
from itertools import combinations

import numpy as np

from neighbor_levels import calibrate, neighbors, random_moments, scores
from recent_levels import sample


class NeighborTest(unittest.TestCase):
    def test_no_wrap(self):
        older, newer = neighbors(np.arange(5))
        np.testing.assert_array_equal(older, [1, 0, 1, 2, 3])
        np.testing.assert_array_equal(newer, [1, 2, 3, 4, 3])

    def test_random_expectation(self):
        m = np.array([.8, .8, 1., 1.2, 1.4])
        for single in (False, True):
            mean, var = random_moments(m, single)
            for i in range(len(m)):
                k = 1 if single or i in (0, len(m)-1) else 2
                other = np.array(list(combinations(np.delete(m, i), k))).mean(1)
                z = .75*m[i]+.25*mean[i]
                expected = ((.75*m[i]+.25*other-.9)**2).mean()
                self.assertAlmostEqual((z-.9)**2+.25**2*var[i], expected)

    def test_only_codes_select_multiplier(self):
        x = sample(44000, .95, [1., .76, .93, 1.46], 2)
        params = np.linspace(.76, 1.46, 4), .25, .25
        y = scores(x, params)
        x[..., 4:] = np.nan
        for name, row in scores(x, params).items():
            np.testing.assert_array_equal(row, y[name])
        np.testing.assert_array_equal(y['quarter'], y['risk'])
        np.testing.assert_array_equal(y['shared'][..., [1, 3, 4]], 0.)

    def test_optimal_weights(self):
        x = np.zeros((13, 2, 28, 6))
        x[..., 0] = np.arange(28) % 4
        x[..., 1] = 1.
        x[..., 2] = .8+.2*x[..., 0]
        x[..., 3] = .7*x[..., 2]+.15*sum(neighbors(x[..., 2]))
        _, risk, gain = calibrate(x, [1., .76, .93, 1.46])
        self.assertAlmostEqual(risk, 0.)
        self.assertAlmostEqual(gain, .3)

    def test_aligned_reversals(self):
        from neighbor_period import PERIODS, schedules

        paths = schedules(2)
        for i, period in enumerate(PERIODS):
            row = paths[2*i]
            np.testing.assert_array_equal(row, -paths[2*i+1])
            np.testing.assert_array_equal(np.flatnonzero(np.diff(row[0]))+1,
                                          np.arange(period*24, 768, period*24))
