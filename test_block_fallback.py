import unittest

import numpy as np

import block_energy as energy
import block_fallback as fallback
import block_strength


class BlockFallbackTest(unittest.TestCase):
    scales = [1.08, .76, .93, 1.46]

    def test_original_controls(self):
        args = (41900, .1, self.scales, 3)
        previous = block_strength.trial(*args)
        x = fallback.trial(*args)
        np.testing.assert_allclose(x[:2, :2, 0], previous[1:, :, 3], atol=1e-14)
        np.testing.assert_allclose(x[:2, :2, 3], previous[1:, :, 0], atol=1e-14)
        np.testing.assert_allclose(x[:2, :2, 5], previous[1:, :, 2], atol=1e-14)

    def test_weighting_and_exclusion(self):
        dots = np.arange(767, dtype=float)[None, None]
        short, long, other = fallback.statistics(dots)
        self.assertEqual(short.shape, (1, 1, 28))
        self.assertEqual(short[0, 0, 0], 11)
        self.assertEqual(long[0, 0, 0], 47)
        self.assertEqual(other[0, 0, 0], (23+94)/2)
        self.assertEqual(short[0, 0, -1], (647+670)/2)
        self.assertAlmostEqual(other[0, 0, 1], np.r_[0:23, 47:95].mean())

    def test_boundaries(self):
        short = np.array([-.21, -.20, -.15, -.10, .09, .10, .15, .20, .21])
        parent = np.full_like(short, .4)
        x = fallback.policies(short, parent, -parent)
        np.testing.assert_array_equal(x[2], [-1, 1, 1, 1, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(x[3], [-1, -1, -1, -1, 0, -1, -1, -1, 1])

    def test_cancellation(self):
        short = np.array([[[.18, -.18, .18, -.18, .16, .03, .03, .03]]])
        y = energy.guarded(short, np.zeros_like(short), np.zeros_like(short))
        np.testing.assert_array_equal(y[2], 0)
        np.testing.assert_array_equal(y[3, 0, 0], [1, -1, 1, -1, 0, 0, 0, 0])

    def test_vectorized_conditions(self):
        x = energy.trial(41901, self.scales, batch=2)
        for i in (0, 2):
            a = fallback.trial(41901, energy.CASES[i][0], self.scales, 2)
            np.testing.assert_allclose(x[:3, i, :6], a[:3, :2].mean(1), atol=1e-14)

    def test_interpolation(self):
        import block_interpolate as interp
        short = np.array([[[-.7, -.4, -.2, 0., .1, .2, .4, .7]]])
        x = interp.multipliers(short, np.zeros_like(short), self.scales)
        _, neg, mid, pos = self.scales
        np.testing.assert_allclose(x[1, 0, 0], [neg, neg, (neg+mid)/2, mid, .75*mid+.25*pos,
                                                (mid+pos)/2, pos, pos])
        self.assertEqual(x[2, 0, 0, 4], mid)
        np.testing.assert_allclose(x[4], mid)

    def test_shared_short_baseline(self):
        import block_interpolate as interp
        x = interp.trial(41902, self.scales, .93, 2)
        y = energy.trial(41902, self.scales, .93, 2)
        idx = [interp.CASES.index(c) for c in energy.CASES]
        np.testing.assert_allclose(x[0, idx, 0], y[0, :, 3], atol=1e-14)
