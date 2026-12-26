import unittest

import numpy as np

import weak_attenuation as prior
import weak_zero as model
from test_route_threshold import example


class WeakZeroTest(unittest.TestCase):
    def test_direct_error_and_swap(self):
        self.assertTrue(set(model.TEST).isdisjoint(prior.TEST))
        _, (scores, _) = example()
        a, b = model.paths(scores)
        a[:, :3] = [[0., -1., 1.], [-1., 0., 1.]]
        b[:, :3] = [0., 0., -1.]
        residual, correction = np.random.default_rng(111).normal(size=(2, *a.shape, 5))
        linear = 2*(residual*correction).sum(-1)
        q = (correction**2).sum(-1)
        m = dict(zip(model.METRICS, model.compare(scores, linear, q).T, strict=True))
        def loss(t):
            return ((residual+np.asarray(t)[..., None]*correction)**2).sum(-1)
        chosen = np.where(a < 0, 1.5, 0.)
        for key, t in [('base', np.where(a < 0, 1.5, .75)), ('half', np.where(a < 0, 1.5, .375)),
                       ('none', 0.), ('strong', 1.5), ('swap', chosen[::-1])]:
            np.testing.assert_allclose(m['zero_vs_'+key], (loss(chosen)-loss(t)).mean(0), atol=1e-13)
        old = prior.compare(scores, linear, q)[:, prior.METRICS.index('all_weak_vs_base')]
        np.testing.assert_allclose(old, m['half_vs_base'], atol=1e-14)
        np.testing.assert_array_equal(m['swap_changed'][:3], [1., 1., 0.])
        for ref in (m['agree_vs_half']+m['disputed_vs_half'], m['cost']-m['benefit'],
                    m['zero_vs_base']-m['half_vs_base']):
            np.testing.assert_allclose(ref, m['zero_vs_half'], atol=1e-14)

    def test_fixed_mask_polynomial(self):
        _, (scores, linear) = example()
        a, b = model.paths(scores)
        q = abs(linear)
        m = dict(zip(model.METRICS, model.compare(scores, linear, q).T))
        def loss(t):
            return t*(linear+t*q)
        for w, s in ((0., 0.), (.25, 1.5), (.4, 1.75)):
            delta = loss(np.where(a < 0, s, w))-loss(np.where(a < 0, 1.5, 0.))
            expected = (w*m['weak_slope_zero']+w*w*m['weak_curvature']
                        +(s-1.5)*m['strong_slope_current']+(s-1.5)**2*m['strong_curvature'])
            np.testing.assert_allclose(delta.mean(0), expected, atol=1e-14)
        b *= -1
        y = model.compare(scores, linear, q)
        for key in ('zero_vs_base', 'zero_vs_half', 'zero_vs_swap'):
            np.testing.assert_array_equal(y[:, model.METRICS.index(key)], m[key])
        np.testing.assert_array_equal(model.aggregate(2, None), 0.)
