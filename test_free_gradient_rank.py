import unittest

import numpy as np

import free_gradient_rank as model
import normalized_gradient_rank
from readout_strength import LENGTH, chain, trajectories
from strong_double import AGES, RHOS


class FreeGradientTest(unittest.TestCase):
    def test_projection(self):
        rng = np.random.default_rng(183)
        keys = trajectories(183, *RHOS, 1, AGES[:1], durations=(LENGTH,))[0, 0]
        corr = rng.uniform(-.6, .6, size=(1, LENGTH))
        values = np.stack([chain(rng.normal(size=(1, LENGTH+1, 16)), corr) for _ in range(2)])
        w, local, gain = rng.random((3, 1, 28))
        args = keys, values, w, local+.25, (gain-.5)/4, corr
        terms = model.simulate(*args, codebook=(.28, .23, .35))
        p, c, _, u, d, a, b, _, estimate = terms
        pred, curvature, _, _ = model.fractions(w, u, d, a, estimate)
        np.testing.assert_allclose(pred, p, atol=1e-15)
        np.testing.assert_allclose(curvature, c, atol=1e-15)
        idx = np.nonzero(np.ones_like(p))
        scores = model.scores((None, terms), idx, high=16.)
        y = u+16*d
        free = w*((y >= 0) & (y <= 2))
        expected = (2*free*d*(estimate-a*y)).sum(-1)/free.sum(-1)
        np.testing.assert_allclose(scores[1], expected[idx], atol=1e-15)
        b.fill(np.nan)
        np.testing.assert_array_equal(scores, model.scores((None, terms), idx, high=16.))
        _, new, old = model.scores((None, terms), idx, high=2.)
        np.testing.assert_array_equal(new, old)

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(normalized_gradient_rank.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
