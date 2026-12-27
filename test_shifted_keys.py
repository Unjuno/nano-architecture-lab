import unittest

import numpy as np

import rounded_keys as prior
import shifted_keys as model
from test_slope_mixture import examples, policy


class ShiftedKeysTest(unittest.TestCase):
    def test_common_phase_exhaustive(self):
        # All jumps lie at multiples of 1/720 for these two half lengths.
        dots = np.random.default_rng(145).integers(-120, 121, (20, 5))/120
        dots[0] = .5
        for bits in model.BITS:
            def codes(x):
                return np.floor(x[..., None]*2**bits+(np.arange(720)+.5)/720)
            a, b = dots[:, :2], dots[:, 2:]
            before = 2*codes(b).sum(1)-3*codes(a).sum(1)
            after = codes(b.mean(1))-codes(a.mean(1))
            masks = [before >= 0, after >= 0, before == 0, after == 0,
                     (before >= 0) != (after >= 0)]
            actual = model.probabilities(dots, bits)
            np.testing.assert_allclose(actual, np.mean(masks, axis=-1), atol=1e-14)
            np.testing.assert_allclose(actual, model.probabilities(dots+.017, bits), atol=1e-14)

    def test_known_cosines(self):
        self.assertTrue(set(model.TEST).isdisjoint(prior.TEST))
        x = np.r_[np.full(707, .98), np.full(60, .93)]
        for bits in model.BITS:
            p, q, t, u, mismatch = model.probabilities(np.stack([x, 1.91-x]), bits)
            a = .05*2**bits
            b = a*60/384
            np.testing.assert_allclose([p, q], [[1-a, 1.], [1-b, 1.]])
            np.testing.assert_allclose(t, 1-a)
            np.testing.assert_allclose(u, 1-b)
            np.testing.assert_allclose(mismatch, [a-b, 0.], atol=1e-13)

    def test_expected_loss(self):
        args = examples()
        gates = np.array([[2., 1., 2., .5], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        dots = np.tile([.98, .98, .98, .93], (4, 1))
        dest = np.zeros((4, 4), int)
        params = 5., 9., policy()[:3], np.ones(3)
        data = model.compare(dest, (*args, gates, dots), *params)
        m = dict(zip(model.METRICS, data.T, strict=True))
        scores = np.zeros((1+2*len(prior.BITS), 4))
        scores[0] = -1.
        old = prior.compare(dest, (*args, gates, scores), *params)
        gap = old[:, prior.METRICS.index('b3_before_vs_143')]
        np.testing.assert_allclose(m['b3_before_vs_after'], -.2*gap, atol=1e-14)
        np.testing.assert_allclose(m['b3_flip_before_vs_after'], 0., atol=1e-14)
        np.testing.assert_allclose(m['b3_gate_before_vs_after'], -.2*gap*(gates[0] > 1), atol=1e-14)
