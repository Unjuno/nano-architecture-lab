import unittest

import numpy as np

import key_refit
import minimax_levels as mm


class MinimaxTest(unittest.TestCase):
    scales = [1.08, .76, .93, 1.46]

    def test_matches_previous_aggregate(self):
        args = 43200, .98, self.scales, 3
        x = mm.moments(*args)
        paired = mm.paired(x)
        prev = key_refit.summary(*args)
        for m in (np.ones(4), np.linspace(.76, 1.46, 4)):
            self.assertAlmostEqual(mm.risk(paired, m).mean(), key_refit.excess(prev, m))

    def test_asymmetric_active_pair(self):
        # Worst of m^2 and 4*(m-1)^2; a dominated row starts with positive weight.
        rows = np.zeros((3, 10))
        rows[:, 0] = [1, 4, 1]
        rows[:, 4] = [0, 4, 0]
        rows[:, 8] = [0, 4, -1]
        m, gap, weights = mm.minimax(rows, (0., 2.))
        self.assertAlmostEqual(m[0], 2/3, places=9)
        self.assertLessEqual(gap, 1e-11)
        self.assertAlmostEqual(weights.sum(), 1.)
        self.assertGreaterEqual(weights.min(), 0.)
        self.assertAlmostEqual(weights[-1], 0.)
        self.assertAlmostEqual(mm.risk(rows, m).max(), 4/9)

    def test_bounds(self):
        rows = np.zeros((2, 10))
        rows[:, :4] = 1
        rows[:, 4:8] = [-1, 0, 1, 3]
        m, gap, _ = mm.minimax(rows, (.75, 1.5))
        np.testing.assert_allclose(m, [.75, .75, 1., 1.5])
        self.assertLessEqual(gap, 1e-11)

    def test_individual_codes_match_direct_risk(self):
        args = 43201, .93, self.scales, 3
        x, linear, a, b = mm.sample(*args)
        summary = mm.moments(*args)
        for bits in (2, 3):
            m = mm.decode_scales(x, self.scales, 'gain', bits)
            expected = ((m-linear)*((m+linear)*a-2*b)).sum(-1).mean(-1)
            actual = mm.risk(summary, np.linspace(.76, 1.46, 4)) if bits == 2 else summary[:, 9]
            np.testing.assert_allclose(actual, expected, atol=1e-14)

    def test_direction_and_iid_weight(self):
        x = np.arange(13*10).reshape(1, 1, 13, 10)
        y = mm.paired(x)
        self.assertEqual(y.shape, (1, 1, 7, 10))
        np.testing.assert_array_equal(y[0, 0, 0], (x[0, 0, 0]+x[0, 0, 1])/2)
        np.testing.assert_array_equal(y[0, 0, -1], x[0, 0, -1])

    def test_multi_condition_bounds(self):
        rng = np.random.default_rng(43200)
        x = rng.random((2, 6, 13, 10))*1e-5
        x[..., 4:8] = x[..., :4]*rng.uniform(.7, 1.6, x[..., :4].shape)
        tables = mm.fit(x, self.scales)
        for kind, data in [('minimax', mm.paired(x)), ('sign_minimax', x)]:
            m, gap = tables[kind]
            self.assertLessEqual(gap, 1e-11)
            for other, _ in tables.values():
                self.assertLessEqual(mm.risk(data.mean(1), m).max(),
                                     mm.risk(data.mean(1), other).max()+1.1e-11)
