import unittest

import numpy as np

import gradient_rank
import high_gradient_rank as model


class HighGradientTest(unittest.TestCase):
    def test_crossing_redraws(self):
        record = None, (np.array([[-12., -7.], [-8., -9.]]),
                        np.array([[2., 0.], [0., 1.]]), np.array([[1., 2.]]), None)
        indices = np.nonzero([[1, 1], [1, 0]])
        values = model.scores(record, indices, scale=1., high=2.)
        np.testing.assert_array_equal(values, [[1, 2, 1], [4, 7, 8], [8, 7, 8]])
        args = (1., np.arange(3.), np.array([1., 2., 4.]))
        gap, high, shuffle, base, delta, changed, linear, quadratic = model.policies(values, *args)
        self.assertEqual(changed, 1)
        t = np.array([2/3, 1/6, 1/6])
        self.assertAlmostEqual(high, np.mean(t*args[1]+t**2*args[2]))
        prior = gradient_rank.policies(values[[0, 2]], *args)
        np.testing.assert_allclose([base, shuffle, delta, gap], [prior[1], prior[2], high-base, linear+quadratic])

    def test_order_including_ties(self):
        values = np.array([[1., 2., 3.], [1., 1., 3.], [2., 2., 5.]])
        args = (1., np.arange(3.), np.zeros(3))
        self.assertEqual(model.policies(values, *args)[4:6], (0., 0))
        values[1, 0] = 0
        self.assertEqual(model.policies(values, *args)[5], 1)
        values[2, 1] = np.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            model.policies(values, *args)

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(gradient_rank.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
