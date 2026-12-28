import unittest

import numpy as np

import midpoint_width
import width_direction as model


class WidthDirectionTest(unittest.TestCase):
    def test_direction_against_three_losses(self):
        values = np.array([[1., 2., 3., 4.], [0.]*4, [-5., -4., -2., 1.], [.1]*4])
        a, b = np.array([0., 2., -3., 0.]), np.arange(4.)**2
        actual, predicted, gap, curvature, full, changed, descent = model.policies(values, 2., a, b)
        old = np.array([1., 2/3, 1/3, 0.])
        new = np.array([1., 1., 0., 0.])
        def loss(t, linear, quadratic):
            x = (1-t)*old+t*new
            return np.mean(x*linear+x*x*quadratic)
        for slope, terms in [(actual, (a, b)), (predicted, values[2:])]:
            start, half, end = [loss(t, *terms) for t in (0., .5, 1.)]
            self.assertAlmostEqual(slope, 4*half-3*start-end)
        self.assertAlmostEqual(gap, actual-predicted)
        self.assertAlmostEqual(full, loss(1., a, b)-loss(0., a, b))
        self.assertAlmostEqual(curvature, 2*(full-actual))
        self.assertLess(predicted, 0.)
        self.assertGreater(actual, 0.)
        self.assertEqual((changed, descent), (1, 0))
        self.assertEqual(model.policies(values, 2., *values[2:])[-1], 1)

    def test_stationary_rows(self):
        for p in ([1., 2.], [-1., 2.]):
            values = np.array([[1., 2.], [0., 1.], p, [0., 0.]])
            result = model.policies(values, 1., np.ones(2), np.ones(2))
            np.testing.assert_array_equal(result, np.zeros(len(model.METRICS)))

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(midpoint_width.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
