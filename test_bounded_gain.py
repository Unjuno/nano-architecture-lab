import itertools
import unittest

import numpy as np

from alternating_gate import contributions, masks
import bounded_gain as model
from gain_fraction import fractions
import strong_double as prior


class BoundedTest(unittest.TestCase):
    def test_limits_and_derivative(self):
        local = np.array([[.2, 1.8, .5, 1.5, 1.]])
        gain = np.array([[-.1, .1, -.2, .2, .12]])
        weights = np.array([[.2, 1., .6, .25, .5]])
        rng = np.random.default_rng(113)
        read, target = rng.normal(size=(2, 2, 1, 5, 3))
        args = weights, local, gain, (read**2).sum(-1), (read*target).sum(-1)
        loss, slope, lo, hi = model.bounded_loss(2.5, *args)
        self.assertTrue(lo[0] and hi[0])
        def direct(t):
            x = np.clip(local+t*gain, 0., 2.)
            return (weights*((x[..., None]*read-target)**2).sum(-1)).sum(-1)
        np.testing.assert_allclose(loss, direct(2.5)-direct(0.))
        np.testing.assert_allclose(slope, (direct(2.500001)-direct(2.5))/1e-6, atol=1e-6)
        weights[0, :2] = 0.
        self.assertFalse(any(x.any() for x in model.bounded_loss(2.5, *args)[2:]))

    def test_code_neighborhoods(self):
        with open('phase_levels.csv') as f:
            levels = model.read_tables(f)['shared', 'before']
        codes = np.array(list(itertools.product(range(4), repeat=5)))
        m = levels[codes]
        distance, turn, _ = masks(codes)
        local = m+sum(contributions(m, turn))
        gain = m+sum(contributions(m, distance))-local
        for scale in (0., 2.5, 4.):
            self.assertTrue((local+scale*gain >= levels.min()-1e-14).all())
            self.assertTrue((local+scale*gain <= levels.max()+1e-14).all())

    def test_unclipped_matches_previous(self):
        self.assertTrue(set(model.TEST).isdisjoint(prior.TEST))
        rng = np.random.default_rng(113)
        weights, gain = rng.random((2, 16, 28))
        gain = (gain-.5)/2
        local = np.ones_like(gain)
        a, b = rng.random((2, 2, 16, 28))
        linear, q, _, _ = fractions(weights, local, gain, a, b)
        m = dict(zip(model.METRICS, model.compare(linear, q, weights, local, gain, a, b).T))
        old = prior.compare(linear, q, linear, q)[:, prior.METRICS.index('vs_none')]
        np.testing.assert_allclose(m['vs_none']-m['vs_two'], old, atol=1e-14)
        np.testing.assert_allclose(m['vs_extrapolation'], 0., atol=1e-14)
        np.testing.assert_allclose(m['vs_two'], m['cost']-m['benefit'], atol=1e-14)
        np.testing.assert_array_equal(model.aggregate(3, None), 0.)
