import unittest

import numpy as np

from timing_gate import trial as baseline
from trend_gain import GRID, classify, select, surface, trial


class TrendTests(unittest.TestCase):
    def test_partial_change(self):
        x = np.full((4, 24), .5)
        x[1, -1] = .95
        x[2, :-1] = .95
        x[3, -1] = .6
        np.testing.assert_array_equal(classify(x), [0, 1, 2, 0])

    def test_clipped_response(self):
        g = np.array([[.9, .4, 1.], [.3, .98, 1.], [.6, .2, 1.]])
        p = np.full_like(g, .7)
        s = np.full_like(g, .4)
        levels = np.array([[.01, .01, 0.], [.01, .01, .01]])
        overlap = np.full((3, 12), .5)
        overlap[1, -4:] = .95
        curves, _, _, _ = surface(g, p, s, levels, overlap, 0)
        for j, a in enumerate(GRID):
            up = np.minimum(1., a*g)
            expected = ((up-g)*(p*(up+g)-2*s)).sum(1)/g.size
            np.testing.assert_allclose(curves[:2, j], expected[:2], atol=1e-15)
        np.testing.assert_array_equal(curves[2], 0.)

    def test_separate_choices(self):
        curves = np.zeros((3, 3, len(GRID)))
        for j in range(3):
            curves[j, j] = (np.arange(len(GRID))-j)**2
        np.testing.assert_array_equal(select(curves, np.zeros(3)), [0, 1, 2])
        np.testing.assert_array_equal(select(curves, np.zeros(3), True), [1, 1, 1])

    def test_minimax_trades_count_for_size(self):
        curves = np.zeros((3, 3, len(GRID)))
        curves[:, 0, :] = 10.
        curves[:, 0, 0] = [0., 0., 5.]
        curves[:, 0, 1] = [1., 1., 1.]
        self.assertEqual(select(curves, np.zeros(3))[0], 0)
        self.assertEqual(select(curves, np.zeros(3), minimax=True)[0], 1)

    def test_lagged_baseline(self):
        result = baseline(10, 34400, .1, batch=8)
        curves, fixed, _, active = trial(10, 34400, .1, 8, batch=8)
        for i, d in enumerate(('rising', 'falling')):
            row = result[8, d, 'all']
            self.assertAlmostEqual(curves[i, :, 13].sum(), row[1])
            self.assertAlmostEqual(fixed[i], row[2])
            self.assertAlmostEqual(active[i], row[0])


if __name__ == '__main__':
    unittest.main()
