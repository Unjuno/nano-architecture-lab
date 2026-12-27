from itertools import permutations
import unittest

import numpy as np

import joint_rank
import oracle_rank as model


class OracleRankTest(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(177)
        for n in range(1, 7):
            for cost in (rng.integers(-3, 4, (n, n)), rng.normal(size=(n, n))*1e-10):
                cols = model.assignment(cost)
                self.assertEqual(sorted(cols), list(range(n)))
                def total(p):
                    return cost[np.arange(n), p].sum()
                self.assertAlmostEqual(total(cols), min(map(total, permutations(range(n)))), delta=1e-22)

    def test_repeated_widths(self):
        values = np.array([[1., 1., 2., 3.], [0., 1., 1., 2.]])
        a, b = np.array([-2., 1., 0., -1.]), np.array([5., 0., 1., 0.])
        gap, best, shuffle, joint, regret = model.policies(values, 1., a, b)
        losses = [np.mean(a*t+b*np.square(t)) for t in permutations([1/6, 1/6, 2/3, 1.])]
        self.assertAlmostEqual(best, min(losses))
        self.assertAlmostEqual(shuffle, np.mean(losses))
        self.assertAlmostEqual(gap, best-shuffle)
        self.assertAlmostEqual(regret, joint-best)
        self.assertGreaterEqual(regret, 0)

    def test_invalid_cost(self):
        for cost in (np.empty((0, 0)), np.ones((2, 3)), [[np.nan]]):
            with self.assertRaises(ValueError):
                model.assignment(cost)

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(joint_rank.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
