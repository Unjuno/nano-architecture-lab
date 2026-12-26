import unittest

import numpy as np

import one_way_mix as model
import route_midpoint as prior
from test_route_threshold import example


class OneWayTest(unittest.TestCase):
    def test_paired_contrasts(self):
        self.assertTrue(set(model.TEST).isdisjoint(prior.TEST))
        _, (scores, linear) = example()
        q = np.abs(linear)/4
        m = dict(zip(model.METRICS, model.compare(scores, linear, q).T))
        old = dict(zip(prior.METRICS, prior.compare(scores, linear, q, (.1, .2)).T))
        d, u = old['down_vs_base'], old['up_vs_base']
        for key, ref in [('vs_base', d), ('vs_both', -u), ('up_minus_down', u-d),
                         ('both_vs_base', old['vs_base']),
                         ('vs_base', m['down_cost']-m['down_benefit'])]:
            np.testing.assert_allclose(m[key], ref, atol=1e-14)
        np.testing.assert_array_equal(model.aggregate(2, None), 0.)

    def test_polynomial(self):
        _, (scores, linear) = example()
        a, b = model.paths(scores)
        q = np.random.default_rng(109).uniform(size=linear.shape)
        m = dict(zip(model.METRICS, model.compare(scores, linear, q).T))
        def loss(t):
            return t*linear+t*t*q
        for name, mask, t in [('down', (a < 0) & (b >= 0), 1.5),
                              ('up', (a >= 0) & (b < 0), .75)]:
            for r in (0., .3, 1., 2.):
                expected = (mask*(loss(t+r*(1.125-t))-loss(t))).mean(0)
                actual = r*m[name+'_slope']+r*r*m[name+'_quadratic']
                np.testing.assert_allclose(actual, expected, atol=1e-14)
        with self.assertRaises(ValueError):
            model.compare(scores, linear, -q)

    def test_swap_preserves_strong_eligibility(self):
        scores = np.zeros((4, 2, 3))
        a, b = model.paths(scores)
        a[:] = [[-1, -1, 0], [-1, 0, -1]]
        b[:] = [[0, 0, -1], [-1, -1, 0]]
        linear = np.array([[1., 2., 3.], [4., 5., 6.]])
        m = dict(zip(model.METRICS, model.compare(scores, linear, linear*0).T))
        np.testing.assert_array_equal(m['down'], [.5, .5, .5])
        np.testing.assert_array_equal(m['swap_changed'], [1., 0., 0.])
        np.testing.assert_array_equal(m['vs_swap'], [.5625, 0., 0.])
