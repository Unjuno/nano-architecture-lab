import unittest

import numpy as np

import midpoint_budget as model
import uniform_budget


class MidpointBudgetTest(unittest.TestCase):
    def test_direct_loss_and_budget(self):
        residual = np.array([1., -2., .3, 1., -1.])
        shift = np.array([.5, .1, -.4, 0., .7])
        for k in (1, 2, 4):
            data = np.array([[2*(residual[s]*shift[s]).sum(), (shift[s]**2).sum(), len(shift[s])]
                             for s in (slice(None, k), slice(k, None))])
            gate = np.arange(len(shift)) < k
            uniform = k/len(shift)
            mid = (gate+uniform)/2
            self.assertAlmostEqual(mid.sum(), k)

            def loss(fraction):
                return ((residual+fraction*shift)**2-residual**2).mean()

            m, g, u = map(loss, (mid, gate, uniform))
            np.testing.assert_allclose(model.policies(data[None])[0],
                                       [m-g, m-u, m, g, u, (g+u)/2-m], atol=1e-14)

    def test_joint_radius(self):
        gaps = np.array([[1., -1.], [1., 3.]])
        lo, hi = model.joint_interval(gaps, 401)
        np.testing.assert_equal(lo, [-1., -1.])
        np.testing.assert_equal(hi, [3., 3.])

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(uniform_budget.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
