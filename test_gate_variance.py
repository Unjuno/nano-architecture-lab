import unittest

import numpy as np

from alternating_gate import observations, scores
from gate_variance import components, moments, paired, redraw


class VarianceTest(unittest.TestCase):
    scales = [1., .76, .93, 1.46]
    levels = np.array([.76, .92, 1.15, 1.46])

    def test_reconstructs_turn_loss_change(self):
        x = observations(45100, self.scales, 2)
        parts = components(x, self.levels)
        self.assertTrue((parts[..., 2] >= 0).all())
        np.testing.assert_allclose(parts.sum(-1), scores(x, self.levels)[:, 2], atol=1e-15)

    def test_redraw_changes_state_terms_without_changing_codes(self):
        x = observations(45101, self.scales, 2)
        y = redraw(45101, self.scales, 2)
        self.assertFalse(np.array_equal(x[:-1, ..., 1:3], y[..., 1:3]))
        z = paired(x[None], y[None], self.levels, self.scales)
        np.testing.assert_allclose(z[0, 0, -1].sum(), scores(x, self.levels)[:12, 2].mean(),
                                   atol=1e-15)
        y[0, 0, 0, 0] += 1
        with self.assertRaises(AssertionError):
            paired(x[None], y[None], self.levels, self.scales)

    def test_covariance_and_conditional_variance(self):
        x = np.random.default_rng(55).normal(size=(25, 2, 3))
        p, s, c, l, q, d, total, within, fraction = moments(x)
        self.assertAlmostEqual(l, p+s+2*c)
        self.assertAlmostEqual(total, l+q+2*d)
        self.assertAlmostEqual(within, x.sum(-1).var(axis=1, ddof=1).mean())
        self.assertAlmostEqual(fraction, within/total)
        x[:, 1] = x[:, 0]
        self.assertEqual(moments(x)[-1], 0.)

    def test_redraw_preserves_observed_dots_and_native_gate(self):
        from alternating_gate import schedules
        from block_scale import block_terms

        args = 45102, .98, schedules(45102, 2)[:2], 2
        original = block_terms(*args)
        repeat = block_terms(*args, innovation_seed=[45102, 55])
        for a, b in zip(original[:2], repeat[:2]):
            np.testing.assert_allclose(a[:-1], b[:-1], atol=1e-13, rtol=0)
        self.assertFalse(np.array_equal(original[3][:-1], repeat[3][:-1]))
