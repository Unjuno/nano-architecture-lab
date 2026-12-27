import unittest

import numpy as np

import gate_agreement as prior
import gate_raise as model
from test_slope_mixture import examples, policy


class GateRaiseTest(unittest.TestCase):
    def test_direct_outputs(self):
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

        selected = risk([.9, 1., 1., 1.])
        double = risk([.8, 1., 1., 1.])
        for key, value in [('vs_129', risk(.9)), ('vs_135', risk([.8, .9, .9, .9])),
                           ('vs_all_up', risk(1.)), ('vs_down', risk([.9, .8, .8, .8])),
                           ('vs_shuffle', .6*risk(1.)+.4*risk(.9))]:
            np.testing.assert_allclose(m[key], selected-value, atol=1e-14)
        np.testing.assert_allclose(m['two_way_vs_shuffle'], double-.6*risk(1.)-.4*risk(.8),
                                   atol=1e-14)
        np.testing.assert_allclose(m['two_way_vs_raise'], old['vs_129'])
        np.testing.assert_allclose(m['vs_129'], m['cost']-m['benefit'])
        np.testing.assert_allclose(m['vs_129']+m['down_vs_129'], 2*m['curvature_cost'], atol=1e-15)
        np.testing.assert_allclose(m['vs_129'], sum(m[k+'_loss'] for k in
                                                    ('only_132', 'only_134', 'neither')))

    def test_invalid_step(self):
        self.assertTrue(set(model.TEST).isdisjoint(prior.TEST))
        with self.assertRaises(ValueError):
            model.compare(None, (), 5., 9., (1., .5, np.array([.2, .99])), None)
