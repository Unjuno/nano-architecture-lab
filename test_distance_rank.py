import unittest

import numpy as np

import distance_rank as model
import oracle_rank


class DistanceRankTest(unittest.TestCase):
    def test_mask_weight_and_repeats(self):
        w = np.array([[1., 3., 100.], [2., 2., 2.]])
        u = np.ones_like(w)
        d = np.array([[.25, -.5, .6], [0., 0., 0.]])
        record = None, (None, None, w, u, d, None, None, np.array([[3., 4.]]), None)
        def evaluate():
            return model.scores(record, [1, 0, 0], scale=1/model.BOOST, high=2.)
        expected = (.25**2+3*.5**2)/4
        np.testing.assert_allclose(evaluate(), [[4, 3, 3], [0, expected, expected]])
        w[0, :2] = 0
        with self.assertRaisesRegex(ValueError, 'positive'):
            evaluate()

    def test_tie_costs(self):
        values = np.array([[1., 2., 3., 4.], [.1, .2, .1, .3]])
        a, b = np.arange(4.), np.arange(4.)**2
        gap, ranked, shuffle, best, regret, first, second = model.policies(values, 2., a, b)
        t = np.array([1., 1/3, 2/3, 0.])
        def loss(x):
            return np.mean(a*x+b*x**2)
        self.assertAlmostEqual(ranked, (loss(t)+loss(t[[2, 1, 0, 3]]))/2)
        prior = oracle_rank.policies(values, 2., a, b)
        np.testing.assert_allclose([best, shuffle], prior[1:3])
        self.assertAlmostEqual(gap, first+second)
        self.assertAlmostEqual(regret, ranked-best)
        values[1] = 0
        self.assertAlmostEqual(model.policies(values, 2., a, b)[0], 0.)

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(oracle_rank.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
