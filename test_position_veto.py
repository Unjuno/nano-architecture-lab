import unittest
from itertools import permutations

import numpy as np

import local_veto
from position_veto import calibrate, decisions, estimates, statistics


class PositionTest(unittest.TestCase):
    def setUp(self):
        self.levels = np.array([.76, .92, 1.15, 1.46])
        rng = np.random.default_rng(49200)
        self.x = rng.random((6, 24, 8, 28, 4))
        self.x[..., 0] = rng.integers(4, size=self.x.shape[:-1])
        self.tables = calibrate(self.x, self.levels)

    def test_partition_and_fallback(self):
        pooled, bands = self.tables
        np.testing.assert_allclose(bands.sum(0), pooled[1], atol=1e-14)
        code = self.x[..., 0].astype(int)
        local, band = decisions(code, (pooled, np.zeros_like(bands)))
        np.testing.assert_array_equal(local, band)

    def test_age_not_other_inputs(self):
        code = np.ones(28, dtype=int)
        pooled, bands = self.tables
        bands[:] = [8, 1., 0.]
        bands[2] = [8, -1., 8.]
        _, y = decisions(code, (pooled, bands))
        np.testing.assert_array_equal(np.flatnonzero(y), np.arange(8, 12))

    def test_previous_local_and_jackknife(self):
        ref = local_veto.scores(self.x, self.levels, self.tables[0])['local']
        y = estimates(*statistics(self.x, self.levels, self.tables, False))
        np.testing.assert_allclose(y[0, :, 4], ref[..., 1].mean(0), atol=1e-14)
        np.testing.assert_allclose(y[1:, :, 4].std(0)*np.sqrt(len(ref)-1),
                                   ref[..., 1].std(0, ddof=1)/np.sqrt(len(ref)), atol=1e-14)

    def test_permute_within_context_including_leave_one_out(self):
        y = np.zeros((4, 2, 10))
        hist = np.zeros((4, 2, 2, 3))
        loss = np.array([1., -2., 5., 3.])
        flags = np.array([1., 0., 0., 1.])
        hist[:, :, 0] = np.stack([np.ones(4), flags, loss], axis=-1)[:, None]
        hist[:, :, 1] = [1., 1., 7.]
        y[:, :, 7] = (7+loss*flags)[:, None]
        result = estimates(y, hist, 2)
        for i, row in enumerate(result):
            keep = np.arange(4) != i-1
            a, b = flags[keep], loss[keep]
            expected = (a@b-np.mean([np.dot(p, b) for p in permutations(a)]))/(2*len(a))
            self.assertAlmostEqual(row[0, 7], expected)

    def test_reversal_support_and_permutation(self):
        from position_veto import reversals
        a = np.zeros((5, 1, 3))
        a[:, 0, 0] = 8
        a[:, 0, 1] = [-1, 1, -1, 1, 1]
        b = a.copy()
        b[-1, 0, 0] = 7
        b[2:4, 0, 1] *= -1
        j, n, pairs, hit, rev, expected = next(reversals(a, b))
        self.assertEqual((j, n, pairs, hit, rev), (0, 4, 4, 1, 1))
        self.assertAlmostEqual(expected, 4/3)
