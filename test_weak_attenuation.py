import itertools
import unittest

import numpy as np

import one_way_mix as prior
import weak_attenuation as model
from test_route_threshold import example


class WeakAttenuationTest(unittest.TestCase):
    def test_direct_output(self):
        self.assertTrue(set(model.TEST).isdisjoint(prior.TEST))
        _, (scores, _) = example()
        a, b = model.paths(scores)
        a[:, :3] = [0., 0., -1.]
        b[:, :3] = [-1., 0., 0.]
        residual, correction = np.random.default_rng(110).normal(size=(2, *a.shape, 5))
        linear = 2*(residual*correction).sum(-1)
        q = (correction**2).sum(-1)
        m = dict(zip(model.METRICS[:-1], model.compare(scores, linear, q).T, strict=True))
        selected = (a >= 0) & (b < 0)
        base = np.where(a < 0, 1.5, .75)
        def loss(t):
            return ((residual+t[..., None]*correction)**2).sum(-1)
        chosen = loss(np.where(selected, .375, base))
        for key, t in [('base', base), ('all_weak', np.where(a >= 0, .375, base)),
                       ('zero', np.where(selected, 0., base)), ('mid', np.where(selected, 1.125, base))]:
            np.testing.assert_allclose(m['vs_'+key], (chosen-loss(t)).mean(0), atol=1e-13)
        prev = dict(zip(prior.METRICS, prior.compare(scores, linear, q).T))
        np.testing.assert_allclose(m['slope'], -prev['up_slope'])
        np.testing.assert_allclose(m['vs_base'], m['slope']+m['quadratic'], atol=1e-14)
        np.testing.assert_allclose(m['vs_base'], m['cost']-m['benefit'], atol=1e-14)

    def test_uniform_subset_and_swap(self):
        dest = np.array([[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 1, 0, 0]])
        scores = np.zeros((4, 2, 4))
        a, b = model.paths(scores)
        a[:] = [[0, 0, -1, 0], [0, -1, -1, 0]]
        b[:] = [[-1, -1, -1, -1], [0, 0, 0, -1]]
        linear = np.array([[1., 4., 8., 12.], [2., 7., 9., 15.]])
        data = model.aggregate(2, (dest, (scores, linear, linear*0)))
        data *= 2*model.COUNT*len(model.RHOS)*len(model.AGES)
        uniform = np.mean([sum(pair) for pair in itertools.combinations([1., 2., 4.], 2)])
        np.testing.assert_allclose(data[..., model.METRICS.index('vs_uniform')],
                                   [[-.375*(5-uniform), 0], [0, 0]], atol=1e-14)
        self.assertAlmostEqual(data[0, 0, model.METRICS.index('vs_swap')], .375)
        np.testing.assert_array_equal(model.aggregate(1, None), 0.)
