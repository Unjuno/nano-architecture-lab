import unittest

import numpy as np

from confirm_age import LAGS, decompose, trial as attribution
from disjoint_gain import estimate
from dimension_shift import shift_keys
from disjoint_gain import RULES, confirm, trial
from key_chain import tangent_samples
from partition_gate import estimates
from persistent_gain import trial as previous


class DisjointTests(unittest.TestCase):
    def test_key_windows(self):
        def dim(keys):
            x = tangent_samples(keys)
            return estimates(x, [np.arange(x.shape[1])], 4)[:, 0]

        keys = shift_keys(6, 8, 37800, .91, 7)[:, 1:]
        samples = tangent_samples(keys)
        for n in (25, 32, 48):
            k = keys[:, :n]
            full = dim(k)
            current = dim(k[:, -12:]) > full
            rules = dict(zip(RULES, confirm(samples[:, :n-2])))
            for lag in (1, 6, 12):
                earlier = dim(k[:, -12-lag:-lag])
                np.testing.assert_array_equal(rules[f'lag{lag}'], current & (earlier > full))
            np.testing.assert_array_equal(rules['lag12_prior'],
                                          current & (earlier > dim(k[:, :-12])))
            np.testing.assert_array_equal(rules['halves'],
                                          (dim(k[:, -12:-6]) > full) & (dim(k[:, -6:]) > full))

    def test_baselines_and_risk(self):
        args = (5, 10, .91, .1, 37801, 7)
        old = previous(*args)
        result = trial(*args)
        np.testing.assert_allclose(result[:3, :5], old[:3], atol=1e-15)
        self.assertTrue(np.all(result[:, 0] <= result[1, 0]))
        np.testing.assert_allclose(result[:, 5], result[:, 1]-result[3, 1], atol=1e-15)

    def test_age_decomposition(self):
        args = (5, 5, .91, .1, 37803, 7)
        ref = trial(*args)
        rows = attribution(*args)
        for lag, row in zip(LAGS, rows, strict=True):
            expected = ref[RULES.index(f'lag{lag}')]
            np.testing.assert_allclose(row[[1, 4, 5, 9]], expected[[0, 1, 2, 4]], atol=1e-15)
            self.assertAlmostEqual(row[2]+row[3], row[1]-row[0])
            self.assertAlmostEqual(row[6]+row[7], row[8])
            self.assertLessEqual(row[2], 0.)

    def test_unpaired_average_excludes_self(self):
        x = tangent_samples(shift_keys(5, 10, 37804, .91, 7)[:, 1:])
        allowed = np.ones(len(x), dtype=bool)
        rows = decompose(x, allowed, np.ones(len(x)), np.zeros(len(x)))
        for lag, row in zip(LAGS, rows):
            full = estimate(x)
            current = estimate(x[:, -10:]) > full
            earlier = estimate(x[:, -10-lag:-lag])
            rates = [np.mean(current & (np.roll(earlier, j) > full))
                     for j in range(1, len(x))]
            self.assertAlmostEqual(row[0]+row[2], np.mean(rates))

    def test_prefix_only(self):
        keys = shift_keys(10, 5, 37802, .93, 9)[:, 1:]
        np.testing.assert_array_equal(confirm(tangent_samples(keys)[:, :26]),
                                      confirm(tangent_samples(keys[:, :28])))


if __name__ == '__main__':
    unittest.main()
