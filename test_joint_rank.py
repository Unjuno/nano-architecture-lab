import unittest

import numpy as np

import joint_rank as model
import key_rank


class JointRankTest(unittest.TestCase):
    def test_cancel(self):
        scores = np.array([[1., 2., 3.], [10., 0., -1.]])
        result = model.policies(scores, 1., np.arange(3), np.arange(3)**2)
        self.assertAlmostEqual(result[0], 0.)
        self.assertNotEqual(result[3], result[4])

    def test_midrank_and_tied_loss(self):
        scores = np.array([[1., 2., 3., 4.], [0., -1., 3., 3.]])
        np.testing.assert_array_equal(model.rank_sum(scores), [-4, -4, 3, 5])
        args = (scores, 2., np.arange(4), np.arange(4)**2)
        gap, joint, shuffle, full, key, dg, dk, a, b = model.policies(*args)
        def loss(t):
            return np.mean(t*args[2]+t**2*args[3])
        t = np.array([1., 2/3, 1/3, 0.])
        self.assertAlmostEqual(joint, (loss(t)+loss(t[[1, 0, 2, 3]]))/2)
        prior = key_rank.policies(*args)
        np.testing.assert_allclose([key, shuffle, full], prior[1:4])
        np.testing.assert_allclose([gap, dg, dk], [a+b, joint-full, joint-key])
        scores[1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            model.policies(*args)

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(key_rank.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
