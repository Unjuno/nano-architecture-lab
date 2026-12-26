import unittest

import numpy as np

from key_switch import BEFORE, streams
from rank_gain import strengths
from rank_shift import HALVES, detectors, rotate, trial
from rank_window import WINDOWS, rolling


class ShiftTests(unittest.TestCase):
    def setUp(self):
        self.keys = next(streams(10, 32700, 4, aligned=True))[2]
        self.changed = rotate(self.keys, 10, 5)

    def test_geometry(self):
        n = BEFORE+1
        np.testing.assert_array_equal(self.keys[:, :n], self.changed[:, :n])
        for part in (slice(BEFORE, None), slice(None, n)):
            def gram(data):
                k = data[:, part]
                return k @ k.transpose(0, 2, 1)
            np.testing.assert_allclose(gram(self.keys), gram(self.changed), atol=1e-14)
        np.testing.assert_array_equal(np.linalg.matrix_rank(self.changed[:, 1:]), 15)
        np.testing.assert_array_equal(np.linalg.matrix_rank(self.changed[:, n:]), 10)
        np.testing.assert_array_equal(self.changed[:, 1:, 0], 0)
        with self.assertRaises(ValueError):
            rotate(self.keys, 10, 6)

    def test_spectra(self):
        k = self.changed[:, 1:]
        reference = dict(strengths(k))
        for n, values in detectors(k):
            np.testing.assert_allclose(values[0], reference[n][:, 0]**2, atol=1e-14)
            for half, level in zip(HALVES[1:], values[1:]):
                w = 2**(-np.arange(n)[::-1]/half)
                sv = np.linalg.svd(k[:, :n]*np.sqrt(w[:, None]), compute_uv=False)
                np.testing.assert_allclose(level, sv[:, 13]**2/w.sum(), atol=1e-14)
        for n, values in rolling(k):
            for window, level in zip(WINDOWS, values):
                block = k[:, max(0, n-(window or n)):n]
                sv = np.linalg.svd(block, compute_uv=False)
                np.testing.assert_allclose(level, sv[:, 13]**2/block.shape[1], atol=1e-14)

    def test_risk_accounting(self):
        rows = trial(10, 32701, 4)
        for (count, offset), row in rows.items():
            if offset != 'all':
                expected = (BEFORE*row[:, 5]+offset*row[:, 6])/(BEFORE+offset)
                np.testing.assert_allclose(row[:, 2], expected, atol=1e-14)
            np.testing.assert_allclose(row[:, 3], row[:, 1]-row[0, 1], atol=1e-14)
            if count == 0:
                np.testing.assert_array_equal(row[:, 0], 0)


if __name__ == '__main__':
    unittest.main()
