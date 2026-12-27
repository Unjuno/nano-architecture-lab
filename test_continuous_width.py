import unittest

import numpy as np

import continuous_width as model
import equal_retained_replication


class ContinuousWidthTest(unittest.TestCase):
    def test_bounds_and_inactive(self):
        old = np.array([.5, .5, .5, 0.])
        new = model.optimize(old, np.array([-4., 0., 2., -9.]), np.ones(4))
        np.testing.assert_allclose(new, [1., .5, 0., 0.])

    def test_linear_tie_and_interior(self):
        old = np.array([.5, .5, .5])
        result = model.optimize(old, np.array([0., 1., 1.]), np.array([2., 0., 0.]))
        np.testing.assert_allclose(result, [.25, .625, .625])
        with self.assertRaises(ValueError):
            model.optimize(old, old, -old)

    def test_optimality(self):
        rng = np.random.default_rng(192)
        for _ in range(100):
            old = rng.uniform(size=8)
            p, q = rng.normal(size=8), rng.uniform(size=8)
            t = model.optimize(old, p, q)
            self.assertAlmostEqual(t.sum(), old.sum())
            self.assertTrue(np.all((t >= 0) & (t <= 1)))
            marginal = p+2*q*t
            self.assertLessEqual(marginal[t > 0].max(), marginal[t < 1].min()+1e-12)

    def test_integer_budget_roundoff(self):
        old = np.array([.5, .5, .5, .5+np.spacing(2.)])
        result = model.optimize(old, np.arange(4.), np.full(4, .1))
        np.testing.assert_array_equal(result, [1., 1., 0., 0.])

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(equal_retained_replication.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
