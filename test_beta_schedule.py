import unittest

import numpy as np

from beta_schedule import best_blocks, gains, predict, simulate
from isotropic import prediction


class BetaTests(unittest.TestCase):
    def test_full_matches_closed_form(self):
        for length in (7, 15):
            np.testing.assert_allclose(predict(15, np.ones(length)),
                                       prediction(15, length), atol=1e-14)

    def test_two_writes(self):
        a, b, d = .8, .6, 15
        # E[dot^2] and E[dot^4] for two independent unit vectors.
        older = ((1-a)**2 + (2*(1-a)*a*b + b*b)/d
                 + 3*(a*b)**2/(d*(d+2)))
        newer = (1-b)**2 * (1 + a*a/d)
        np.testing.assert_allclose(predict(d, [a, b], sigma=0.), [older, newer])

    def test_grid_against_scalar_search(self):
        for length in (7, 15):
            rates, risk, count = best_blocks(length, 50)
            base = predict(15, np.ones(length))
            candidates = []
            for a, b in np.ndindex(11, 11):
                x = np.r_[np.repeat([.5 + a/20, .5 + b/20], length//2), 1.]
                error = predict(15, x, gate=gains(15, x))
                if np.all(error <= base + 1e-12):
                    candidates.append(error.mean())
            self.assertEqual(count, len(candidates))
            self.assertAlmostEqual(risk, min(candidates))
            self.assertEqual(rates[-1], 1.)

    def test_anchor_and_position_predictions(self):
        rng = np.random.default_rng(27730)
        keys = rng.normal(size=(4096, 8, 16))
        keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
        rates = np.array([1., .35, .7, .9, .8, .4, 1.])
        gate = gains(15, rates)
        observed = simulate(keys, rates, gate)
        self.assertAlmostEqual(observed[0], .03**2)
        self.assertAlmostEqual(observed[-1], .03**2)
        np.testing.assert_allclose(observed[1:], predict(15, rates, gate=gate),
                                   atol=.015)
