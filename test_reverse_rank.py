import itertools
import unittest

import numpy as np

import rank_shuffle
import reverse_rank as model


class ReverseRankTest(unittest.TestCase):
    def test_tied_permutation_enumeration(self):
        scores = np.array([1., 3., 1., 2.])
        residual = np.array([1., -2., .3, 1.])
        shift = np.array([.5, .1, -.4, 0.])
        widths, _ = model.fractions(scores, 1.)
        first, second = model.reverse_moments(scores, widths)
        self.assertAlmostEqual(first.sum(), widths.sum())
        self.assertAlmostEqual(second.sum(), (widths**2).sum())
        self.assertGreater(second[0], first[0]**2)

        def loss(t):
            return ((residual+t*shift)**2-residual**2).mean()

        all_orders = list(itertools.permutations(widths))
        reverse_orders = [t for t in all_orders if min(t[0], t[2]) >= t[3] >= t[1]]
        g, rev, random, linear, quadratic, vs_rank, cost = model.policies(
            scores, 1., 2*residual*shift, shift**2)
        self.assertAlmostEqual(rev, np.mean([loss(t) for t in reverse_orders]))
        self.assertAlmostEqual(random, np.mean([loss(t) for t in all_orders]))
        self.assertAlmostEqual(g, linear+quadratic)
        self.assertAlmostEqual(vs_rank, rev-loss(widths))
        self.assertAlmostEqual(cost, rev-loss(first))

    def test_no_ties(self):
        scores = [2., 1., 3.]
        widths, _ = model.fractions(scores, 1.)
        first, second = model.reverse_moments(scores, widths)
        np.testing.assert_equal(first, widths[[0, 2, 1]])
        np.testing.assert_equal(second, first**2)

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(rank_shuffle.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
