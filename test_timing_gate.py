import unittest

import numpy as np

from key_switch import BEFORE, OFFSETS, streams
from rank_shift import rotate
from tier_gain import trial as prior
from timing_mix import bounds
from timing_gate import FIELDS, LAGS, compare, trial


class TimingTests(unittest.TestCase):
    def test_switch_preserves_prefix_and_rotation_boundary(self):
        original = next(streams(10, 33900, 8, aligned=True))[2]
        for lag in LAGS:
            switch = BEFORE+lag
            a, b, keys = next(streams(10, 33900, 8, aligned=True, switch=switch))
            stop = min(switch, BEFORE)+1
            np.testing.assert_array_equal(keys[:, :stop], original[:, :stop])
            changed = rotate(keys, 10, 5)
            np.testing.assert_array_equal(changed[:, :BEFORE+1], keys[:, :BEFORE+1])
            adjacent = (changed[:, 1:-1]*changed[:, 2:]).sum(-1)
            np.testing.assert_allclose(adjacent[:, :switch-1], a)
            np.testing.assert_allclose(adjacent[:, switch-1:], b)

    def test_symmetric_accounting(self):
        zero = np.zeros(2)
        before = (np.array([1., 0.]), np.array([2., -4.]), zero)
        after = (np.array([0., 1.]), np.array([6., 2.]), zero)
        row = dict(zip(FIELDS, compare(after, before, 10)))
        self.assertEqual(row['flip'], 1)
        self.assertEqual(row['mask'], -2.5)
        self.assertEqual(row['response'], 2.5)
        self.assertEqual(row['vs_sync'], 0)

    def test_mixture_intersection(self):
        rows = np.array([[1, -3], [-3, 1], [-1, -1]])
        np.testing.assert_allclose(bounds(rows), [.25, .75])
        empty = rows.copy()
        empty[-1] = 1
        low, high = bounds(np.stack([rows, empty]))
        np.testing.assert_array_equal(low > high, [False, True])

    def test_previous_and_aggregation(self):
        for dim in (15, 10):
            rows = trial(dim, 33901, .1, 8)
            baseline = prior(dim, 33901, .1, 8)['strict']
            np.testing.assert_allclose(rows[0, 'both', 'all'][1:4], baseline[:3])
            for lag in LAGS:
                avg = rows[lag, 'both', 'all']
                pieces = [rows[lag, d, n] for d in ('rising', 'falling') for n in OFFSETS]
                np.testing.assert_allclose(avg, np.mean(pieces, axis=0))
                self.assertAlmostEqual(avg[4], avg[5]+avg[6])
                self.assertAlmostEqual(avg[4], avg[1]-baseline[0])


if __name__ == '__main__':
    unittest.main()
