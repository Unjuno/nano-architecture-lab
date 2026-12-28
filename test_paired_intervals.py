import unittest

import numpy as np

from paired_intervals import simultaneous


class PairedIntervalsTest(unittest.TestCase):
    def test_against_direct_resampling_and_chunk_invariance(self):
        data = np.random.default_rng(7).normal(size=(19, 3))
        data[:, 2] += 3*data[:, 0]
        n = len(data)
        mean = data.mean(0)
        se = data.std(0, ddof=1)/np.sqrt(n)
        draws = data[np.random.default_rng(86).choice(n, (723, n))].mean(1)
        factor = np.quantile(np.max(abs((draws-mean)/se), axis=1), .95)
        for chunk in (1, 37, 800):
            *results, multiplier = simultaneous(data, 86, draws=723, chunk=chunk)
            self.assertAlmostEqual(multiplier, factor)
            np.testing.assert_allclose(results, [mean, se, mean-factor*se, mean+factor*se])

    def test_constant_columns_and_invalid_data(self):
        x = np.ones((31, 3))*.3
        mean, se, lo, hi, multiplier = simultaneous(x, 5, draws=11)
        np.testing.assert_array_equal(lo, x[0])
        np.testing.assert_array_equal(hi, mean)
        np.testing.assert_array_equal(se, [0., 0., 0.])
        self.assertEqual(multiplier, 0)
        for values in ([1., 2.], [[1.]], [[1.], [np.nan]], np.empty((3, 0))):
            with self.assertRaises(ValueError):
                simultaneous(values, 5, draws=6)
