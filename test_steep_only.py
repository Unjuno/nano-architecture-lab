import io
import unittest

import numpy as np

import shrink_slope as prior
import steep_only as model
from test_slope_mixture import examples, policy


class SteepOnlyTest(unittest.TestCase):
    def test_four_choices(self):
        args = examples()
        p, _, w, u, d, a, b = args
        params = dict(scale=5., high=9., policy=policy()[:3])
        result = model.compare(*args, **params)
        m = dict(zip(model.METRICS, result.T, strict=True))
        old = dict(zip(prior.METRICS, prior.compare(*args, **params).T, strict=True))
        np.testing.assert_allclose(m['vs_129'], old['steep_vs_slope'])
        np.testing.assert_allclose(m['vs_130'], -old['shallow_vs_slope'])
        top = p <= -10
        steep = p < -11
        chosen = np.where(steep, .8, .2)
        x = np.clip(u+5.625*d, 0., 2.)
        y = np.clip(u+9*d, 0., 2.)

        def risk(r):
            z = x+np.asarray(r)[..., None]*(y-x)
            return (top*(w*(a*z-b)**2).sum(-1)).mean(0)

        for key, r in [('vs_shared', .7), ('vs_shallow_only', np.where(steep, .9, .45)),
                       ('vs_swap', np.where(top & top[::-1], chosen[::-1], chosen))]:
            np.testing.assert_allclose(m[key], risk(chosen)-risk(r), atol=1e-14)
        for key in model.PRIMARY:
            np.testing.assert_allclose(m[key], m['cost_'+key]-m['benefit_'+key])
        self.assertTrue(np.all(m['steep_slope_after'] <= m['steep_slope_before']))

    def test_sample(self):
        self.assertTrue(set(prior.TEST).isdisjoint(model.TEST))
        with self.assertRaises(ValueError):
            model.report(io.StringIO(), [], 5., high=9., policy=policy()[:3])
