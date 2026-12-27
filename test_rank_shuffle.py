import itertools
import unittest

import numpy as np

import rank_budget
import rank_shuffle as model


class RankShuffleTest(unittest.TestCase):
    def test_enumeration_with_ties(self):
        residual = np.array([1., -2., .3, 1.])
        shift = np.array([.5, .1, -.4, 0.])
        scores = [1., 1., 2., 3.]
        for threshold in (1., 2.):
            widths, _ = model.fractions(scores, threshold)
            gap, rank, shuffle, linear, quadratic, penalty = model.policies(
                scores, threshold, 2*residual*shift, shift**2)

            def loss(t):
                return ((residual+t*shift)**2-residual**2).mean()

            self.assertAlmostEqual(rank, loss(widths))
            self.assertAlmostEqual(shuffle, np.mean([loss(t) for t in itertools.permutations(widths)]))
            self.assertAlmostEqual(gap, linear+quadratic)
            self.assertAlmostEqual(penalty, shuffle-loss(widths.mean()))

    def test_constant_effects(self):
        values = model.policies([1., 2., 3.], 1., np.ones(3), np.ones(3))
        self.assertAlmostEqual(values[0], 0.)
        self.assertGreater(values[-1], 0.)

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(rank_budget.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
