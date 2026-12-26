import unittest

import numpy as np

from corr_guard import score as guard
from corr_range import FIELDS, observations, trial
from high_bypass import trial as previous
from key_switch import streams


class CorrelationTests(unittest.TestCase):
    def test_stationary_inner_products(self):
        for rho in (.5, .9, .98):
            k = next(streams(8, 35400, 4, shifts=((rho, rho),)))[2]
            dots = (k[:, 1:-1]*k[:, 2:]).sum(-1)
            np.testing.assert_allclose(dots, rho, atol=1e-14)

    def test_reference_and_effect_partition(self):
        for noise in (0., .1):
            ref = previous(10, 35401, noise, 24, False, 8)
            row = dict(zip(FIELDS, trial(10, 35401, .95, noise, 8)))
            self.assertAlmostEqual(row['relaxed'], ref[3])
            self.assertAlmostEqual(row['bypass'], ref[4])
            row = dict(zip(FIELDS, trial(5, 35401, .9, noise, 8)))
            self.assertAlmostEqual(row['bypass']-row['relaxed'], row['vs_relaxed'])
            self.assertAlmostEqual(row['forced_vs_loose'], row['vs_relaxed']+row['missed'])
            if not noise:
                self.assertAlmostEqual(row['forced_vs_loose'], row['stable_vs_relaxed'])

    def test_guard_boundaries_and_groups(self):
        for args in observations(5, 35402, .9, 0., 8):
            low = guard(*args[:-1], np.full(8, 6.))
            high = guard(*args[:-1], np.full(8, 7.))
            self.assertEqual(low[3], low[2])
            self.assertEqual(high[3], high[1])
            self.assertEqual(low[2], 0.)
        for args in observations(5, 35402, .94, 0., 8):
            values = guard(*args)
            self.assertEqual(values[1], values[2])
            self.assertEqual(values[1], values[3])


if __name__ == '__main__':
    unittest.main()
