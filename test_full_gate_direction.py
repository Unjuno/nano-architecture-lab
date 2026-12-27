import unittest

import numpy as np

import full_gate_direction as model
import replicate_two_way as prior
from test_slope_mixture import examples, policy


class FullDirectionTest(unittest.TestCase):
    def test_against_direct_outputs(self):
        p, c, w, u, d, a, b = examples()
        p[0, :] = -12.
        gates = np.array([[2., 1., 2., 1.], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        args = (np.zeros((4, 4), int), (p, c, w, u, d, a, b, gates), 5., 9.,
                policy()[:3], np.ones(3))
        m = dict(zip(model.METRICS, model.compare(*args).T, strict=True))
        old = dict(zip(prior.METRICS, prior.compare(*args).T, strict=True))
        x, y = [np.clip(u+t*d, 0., 2.) for t in (5.625, 9.)]

        def risk(r):
            z = x+np.where(p < -11, r, .2)[..., None]*(y-x)
            return ((p <= -10)*(w*(a*z-b)**2).sum(-1)).mean(0)

        chosen = risk([.8, 1., .8, 1.])
        for key, ratio in [('vs_129', .9), ('vs_132', [.8, .9, .8, .9]),
                           ('vs_137', [.8, 1., 1., 1.]), ('vs_reverse', [1., .8, 1., .8])]:
            np.testing.assert_allclose(m[key], chosen-risk(ratio), atol=1e-14)
        np.testing.assert_allclose(m['vs_shuffle'], chosen-.6*risk(.8)-.4*risk(1.), atol=1e-14)
        np.testing.assert_allclose(m['vs_137'], -old['vs_full_only'], atol=1e-14)
        np.testing.assert_array_equal(m['changed'], [0., 0., .5, 0.])
        np.testing.assert_allclose(m['vs_129'], m['vs_132']+m['lowered_vs_129'])
        gates[1:] = 0.
        other = dict(zip(model.METRICS, model.compare(*args).T, strict=True))
        for key in set(m)-{'vs_137', 'changed'}:
            np.testing.assert_array_equal(m[key], other[key])

    def test_frozen(self):
        self.assertTrue(set(model.TEST).isdisjoint(prior.TEST))
        self.assertEqual(model.PRIMARY, ('vs_129', 'vs_132'))
