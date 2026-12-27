import unittest

import numpy as np

import paired_origins
import tie_gate as model
from test_slope_mixture import examples


class TieGateTest(unittest.TestCase):
    def test_new_seeds(self):
        self.assertTrue(set(model.TEST).isdisjoint(paired_origins.TEST))
        self.assertEqual(len(model.TEST), 4096)

    def test_direct_loss(self):
        p, c, w, u, d, a, b = examples()
        p[0, :] = -12.
        gates = np.array([[2., 1., 2., .5], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        dest = np.zeros((4, 4), int)
        dest[:, 1] = [0, 1, 0, 1]
        params = (5., 9., (1., .7, np.array([.2, .8])), np.ones(3))
        x, y = [np.clip(u+t*d, 0., 2.) for t in (5.625, 9.)]

        def risk(r):
            z = x+np.where(p < -11, r, .2)[..., None]*(y-x)
            return ((p <= -10)*(w*(a*z-b)**2).sum(-1)).mean(0)

        strong = gates[0] > 1
        gated = risk(np.where(strong, .75, 1.))
        controls = dict(vs_increase=risk(.75), vs_decrease=risk(1.),
                        vs_coin=(risk(.75)+risk(1.))/2, vs_midpoint=risk(.875),
                        vs_reverse=risk(np.where(strong, 1., .75)))
        for delta in (.05, 0., .25):
            dots = np.tile(np.r_[np.full(707, .98), np.full(60, .98-delta)], (4, 1))
            dots[dest[:, 1] == 1] = (1.96-delta)-dots[dest[:, 1] == 1]
            data = model.compare(dest, (p, c, w, u, d, a, b, gates, dots), *params)
            m = dict(zip(model.METRICS, data.T, strict=True))
            for bits in model.BITS:
                t = max(0., 1-delta*2**bits)
                key = f'b{bits}_'
                np.testing.assert_allclose(m[key+'tie'], t, atol=1e-12)
                for name, other in controls.items():
                    np.testing.assert_allclose(m[key+name], t*(gated-other), atol=1e-12)
                if delta:
                    raw = risk(np.where(dest[:, 1] == 1, .75, 1.))
                    np.testing.assert_allclose(m[key+'vs_143'], t*(gated-raw), atol=1e-12)
                    np.testing.assert_allclose(m[key+'vs_140'], (1-t)*(raw-gated), atol=1e-12)
