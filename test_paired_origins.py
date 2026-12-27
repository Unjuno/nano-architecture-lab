import unittest

import numpy as np

import paired_origins as model
from test_slope_mixture import examples, policy


class PairedOriginsTest(unittest.TestCase):
    def test_analytical_loss_and_decomposition(self):
        args = examples()
        p, c, w, u, d, a, b = args
        p[0, :] = -12.
        gates = np.array([[2., 1., 2., .5], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        dest = np.zeros((4, 4), int)
        dest[:, 1] = [0, 1, 0, 1]
        rising = dest[:, 1] == 1
        dots = np.tile(np.r_[np.full(707, .98), np.full(60, .93)], (4, 1))
        dots[rising] = 1.91-dots[rising]
        result = model.compare(dest, (*args, gates, dots), 5., 9., policy()[:3], np.ones(3))
        m = dict(zip(model.METRICS, result.T, strict=True))
        x, y = [np.clip(u+t*d, 0., 2.) for t in (5.625, 9.)]

        def risk(r):
            z = x+np.where(p < -11, r, .2)[..., None]*(y-x)
            return ((p <= -10)*(w*(a*z-b)**2).sum(-1)).mean(0)

        gap = risk(.8)-risk(1.)
        for bits in model.BITS:
            key = f'b{bits}_'
            fraction = .05*2**bits*(1-60/384)
            base = -gap*~rising
            averaged = fraction*base
            np.testing.assert_allclose(m[key+'fixed'], base, atol=1e-14)
            np.testing.assert_allclose(m[key+'uniform'], averaged, atol=1e-14)
            np.testing.assert_allclose(m[key+'attenuation'], averaged-base, atol=1e-14)
            for part in (m[key+'before_shift']-m[key+'after_shift'],
                         m[key+'decrease']+m[key+'increase']):
                np.testing.assert_allclose(part, m[key+'attenuation'], atol=1e-14)
            flip = (fraction-int(bits == 4))*gap*rising
            np.testing.assert_allclose(m[key+'flip_attenuation'], flip, atol=1e-14)
            expected = np.where(gates[0] > 1, averaged-base, flip)
            np.testing.assert_allclose(m[key+'gate_attenuation'], expected, atol=1e-14)

    def test_disjoint(self):
        for prior in (model.fixed, model.uniform):
            self.assertTrue(set(model.TEST).isdisjoint(prior.TEST))
