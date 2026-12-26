import unittest

import numpy as np

import route_headroom
import strong_double as model
import weak_zero as prior
from readout_strength import LENGTH, chain, trajectories


class StrongDoubleTest(unittest.TestCase):
    def test_frozen_projection(self):
        self.assertTrue(set(model.TEST).isdisjoint(prior.TEST))
        rng = np.random.default_rng(93624)
        keys = trajectories(93624, *model.RHOS, 1, model.AGES[:1], durations=(LENGTH,))[0, 0]
        corr = rng.uniform(-.6, .6, size=(1, LENGTH))
        values = np.stack([chain(rng.normal(size=(1, LENGTH+1, 16)), corr) for _ in range(2)])
        w, local, gain = rng.random((3, 1, 28))
        args = keys, values, w, local+.25, (gain-.5)/4, corr
        levels = (.28, .23, .35)
        scores, linear, q = route_headroom.simulate(*args, codebook=(levels, 1.39), with_loss=True)
        pred, curvature, actual, square = model.simulate(*args, codebook=levels)
        weak, strong = model.losses(pred, curvature)
        np.testing.assert_allclose(strong-weak, scores[0], atol=1e-15)
        np.testing.assert_array_equal(actual, linear)
        np.testing.assert_array_equal(square, q)
        old = prior.compare(scores, linear, q)
        m = dict(zip(model.METRICS, model.compare(pred, curvature, actual, square).T))
        np.testing.assert_allclose(m['previous_vs_base'], old[:, prior.METRICS.index('zero_vs_base')])

    def test_output_and_ties(self):
        rng = np.random.default_rng(112)
        pred = np.array([[-2.25, -2., -2.1, -3.], [-3., -2.1, 0., 2.]])
        residual, correction = rng.normal(size=(2, 2, 4, 5))
        linear = 2*(residual*correction).sum(-1)
        q = (correction**2).sum(-1)
        m = dict(zip(model.METRICS, model.compare(pred, np.ones_like(pred), linear, q).T, strict=True))
        def loss(t):
            return ((residual+np.asarray(t)[..., None]*correction)**2).sum(-1)
        mask = pred < -2.25
        chosen = loss(2*mask)
        for key, t in [('previous', 1.5*mask), ('uniform', 2.), ('none', 0.),
                       ('swap', 2*mask[::-1]), ('base', np.where(mask, 1.5, .75))]:
            np.testing.assert_allclose(m['vs_'+key], (chosen-loss(t)).mean(0), atol=1e-13)
        np.testing.assert_allclose(m['rescore_vs_fixed'],
                                   (loss(2*(pred < -2))-chosen).mean(0), atol=1e-13)
        np.testing.assert_array_equal(m['newly_strong'], [.5, .5, .5, 0.])
        np.testing.assert_allclose(m['vs_previous'], m['cost']-m['benefit'], atol=1e-14)

    def test_bounds(self):
        model.check_bounds(np.array([1., 1.]), np.array([-.5, .5]))
        for gain in (-.51, .51, np.nan):
            with self.assertRaises(ValueError):
                model.check_bounds(np.array([1.]), np.array([gain]))
