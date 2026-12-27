import unittest

import numpy as np

import prefix_rank as model
import reverse_rank


class PrefixRankTest(unittest.TestCase):
    def test_ties_use_full_widths(self):
        gates = np.array([[1., 2., 3., 4.], [2., 1., 1., 3.], [4., 3., 2., 1.]])
        linear = np.array([1., -2., 0., 3.])
        quadratic = np.array([2., 1., 3., 4.])
        gap, early, random, full, change, first, second, changed = model.policies(
            gates, 2., linear, quadratic)

        def loss(t):
            return np.mean(t*linear+t**2*quadratic)

        a = np.array([1/3, 1., 2/3, 0.])
        self.assertAlmostEqual(early, (loss(a)+loss(a[[0, 2, 1, 3]]))/2)
        prior = reverse_rank.policies(gates[0], 2., linear, quadratic)
        self.assertAlmostEqual(full, prior[1])
        self.assertAlmostEqual(random, prior[2])
        self.assertAlmostEqual(change, early-full)
        self.assertEqual(changed, 1)
        gates[1] = gates[0]**2
        self.assertEqual(model.policies(gates, 2., linear, quadratic)[-1], 0)
        self.assertAlmostEqual(gap, first+second)

    def test_constant_prefix_is_shuffle(self):
        gates = np.array([[1., 2., 3.], [0., 0., 0.]])
        args = (1., np.arange(3), np.arange(3)**2)
        self.assertAlmostEqual(model.policies(gates, *args)[0], 0.)
        gates[1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            model.policies(gates, *args)

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(reverse_rank.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
