import unittest

import numpy as np

import midpoint_budget
import rank_budget as model


class RankBudgetTest(unittest.TestCase):
    def test_ties_threshold_and_total(self):
        scores = [4., 1., 1., 2., 3.]
        for threshold in (1., 2., 3.):
            rank, gate = model.fractions(scores, threshold)
            p = gate.mean()
            expected = p+min(p, 1-p)*np.array([1., -.75, -.75, 0., .5])
            np.testing.assert_allclose(rank, expected)
            self.assertAlmostEqual(rank.sum(), gate.sum())
            self.assertTrue(np.all((rank >= 0) & (rank <= 1)))
        with self.assertRaisesRegex(ValueError, 'both'):
            model.fractions([1., 1.], 1.)

    def test_direct_loss(self):
        residual = np.array([1., -2., .3, 1.])
        shift = np.array([.5, .1, -.4, 0.])
        result = model.policies([1., 2., 3., 4.], 2., 2*residual*shift, shift**2)
        def loss(t):
            return ((residual+t*shift)**2-residual**2).mean()
        r, g, u = map(loss, (np.arange(4)/3, np.array([0, 0, 1, 1]), .5))
        np.testing.assert_allclose(result[:5], [r-g, r, g, u, r-u], atol=1e-15)
        self.assertAlmostEqual(result[0], sum(result[-2:]))

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(midpoint_budget.TEST))
        self.assertEqual(len(model.TEST), 8192)
