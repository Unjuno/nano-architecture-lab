import unittest

import numpy as np

import weak_gate_raise as prior
import gate_endpoint as model
from test_slope_mixture import examples


class GateEndpointTest(unittest.TestCase):
    def test_direct_and_prior(self):
        p, c, w, u, d, a, b = examples()
        p[0, :] = -12.
        gates = np.array([[2., 1., 2., .5], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        args = (np.zeros((4, 4), int), (p, c, w, u, d, a, b, gates), 5., 9.,
                (1., .7, np.array([.2, .8])), np.ones(3))
        m = dict(zip(model.METRICS, model.compare(*args).T, strict=True))
        old = dict(zip(prior.METRICS, prior.compare(*args).T, strict=True))
        x, y = [np.clip(u+t*d, 0., 2.) for t in (5.625, 9.)]

        def risk(r):
            z = x+np.where(p < -11, r, .2)[..., None]*(y-x)
            return ((p <= -10)*(w*(a*z-b)**2).sum(-1)).mean(0)

        chosen = risk([.75, 1., .75, 1.])
        for key, ratio in [('vs_129', .8), ('vs_138', [.75, .85, .75, .85]),
                           ('vs_132', [.75, .8, .75, .8]), ('vs_139', [.8, .85, .8, .85]),
                           ('vs_reverse', [1., .75, 1., .75]), ('vs_weak_only', [.8, 1., .8, 1.]),
                           ('vs_mean', .85), ('vs_all_high', 1.), ('vs_all_down', .75)]:
            np.testing.assert_allclose(m[key], chosen-risk(ratio), atol=1e-14)
        np.testing.assert_allclose(m['vs_shuffle'], chosen-.6*risk(.75)-.4*risk(1.), atol=1e-14)
        np.testing.assert_allclose(m['vs_138'], -old['vs_ceiling'])
        np.testing.assert_allclose(m['vs_132'], old['ceiling_vs_129'])
        np.testing.assert_allclose(m['vs_129'], m['vs_132']+m['vs_weak_only'])
        np.testing.assert_allclose(m['vs_mean'], m['vs_shuffle']+m['shuffle_vs_mean'])
        self.assertTrue(np.all(m['shuffle_vs_mean'] >= 0.))
        np.testing.assert_array_equal(m['ties'], [0., .5, 0., 0.])
        np.testing.assert_allclose(m['vs_129'], m['cost']-m['benefit'])
        gates[1:] = 0.
        np.testing.assert_array_equal(model.compare(*args), np.stack(list(m.values()), axis=-1))

    def test_frozen(self):
        self.assertTrue(set(model.TEST).isdisjoint(prior.TEST))
        self.assertEqual(model.PRIMARY, ('vs_129', 'vs_138'))
