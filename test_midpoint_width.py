import unittest

import numpy as np

import continuous_width_replication
import midpoint_width as model


class MidpointWidthTest(unittest.TestCase):
    def test_support_budget_and_decomposition(self):
        values = np.array([[1., 2., 3., 4.], [0.]*4, [-5., -4., -2., 1.], [0.]*4])
        a, b = np.arange(4.), np.arange(4.)**2
        gap, mid, skip, full, delta, first, second, changed = model.policies(values, 2., a, b)
        old = np.array([1., 2/3, 1/3, 0.])
        new = np.array([1., 1., 0., 0.])
        def loss(t):
            return np.mean(a*t+b*t**2)
        actual = np.array([model.policies(values, 2., row, np.zeros(4))[1]*4
                           for row in np.eye(4)])
        np.testing.assert_allclose(actual, (old+new)/2)
        np.testing.assert_array_equal(actual > 0, old > 0)
        self.assertAlmostEqual(actual.sum(), old.sum())
        np.testing.assert_allclose([skip, full, mid], [loss(old), loss(new), loss(actual)])
        self.assertAlmostEqual(gap, first+second)
        self.assertAlmostEqual(delta, mid-full)
        self.assertEqual(changed, 1)

    def test_all_skipped(self):
        values = np.array([[1., 2.], [0., 1.], [1., 2.], [0., 0.]])
        result = model.policies(values, 1., np.arange(2.), np.ones(2))
        np.testing.assert_array_equal(result, np.zeros(len(model.METRICS)))

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(continuous_width_replication.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
