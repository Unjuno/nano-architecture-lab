import unittest

import numpy as np

from correlated_power import MarkovPower, chain, score
from lab import step, unit
from streaming_power import MeanPower
from value_sign import score as sign_score


class CorrelatedPowerTest(unittest.TestCase):
    def test_expected_gram_and_cross_moment(self):
        # Explicit vectors whose Gram equals the expected Gram of the chain.
        rng = np.random.default_rng(40)
        batch, length = 4, 21
        v = np.zeros((batch, length, length))
        v[:, 0, 0] = 1
        state = np.zeros((batch, 6, length))
        keys = [unit(rng.normal(size=(batch, 6))) for _ in range(length)]
        tracker = MarkovPower(keys[0])
        state, _ = step(state, keys[0], v[:, 0], keys[0])
        for n in range(1, length):
            r = rng.uniform(-.95, .95, batch)
            v[:, n] = r[:, None]*v[:, n-1]
            v[:, n, n] = np.sqrt(1-r*r)
            alpha, beta = rng.uniform(.5, 1., 2)
            result = tracker.push(keys[n], corr=r, alpha=alpha, beta=beta)
            state, _ = step(state, keys[n], v[:, n], keys[n], alpha=alpha, beta=beta)
            np.testing.assert_allclose(tracker.c, state @ state.transpose(0, 2, 1), atol=1e-14)
            np.testing.assert_allclose(tracker.h, (state*v[:, n, None]).sum(2), atol=1e-14)
            if n > 1:
                reads = np.stack(keys[1:n], axis=1) @ state
                np.testing.assert_allclose(result, (reads**2).sum(2).mean(1), atol=1e-14)
            else:
                self.assertIsNone(result)

    def test_zero_matches_key_only(self):
        rng = np.random.default_rng(41)
        anchor = unit(rng.normal(size=(5, 4)))
        a, b = MarkovPower(anchor), MeanPower(anchor)
        for _ in range(8):
            key = unit(rng.normal(size=anchor.shape))
            a.push(key, corr=0.)
            b.push(key)
            np.testing.assert_array_equal(a.c, b.c)

    def test_chain_cosines(self):
        rng = np.random.default_rng(42)
        raw = rng.normal(size=(7, 18, 16))
        for c in (-.8, rng.uniform(-.9, .9, (7, 17))):
            v = chain(raw, c)
            np.testing.assert_allclose(np.linalg.norm(v, axis=2), 1.)
            np.testing.assert_allclose((v[:, 1:]*v[:, :-1]).sum(2), c, atol=1e-14)

    def test_sign_gates(self):
        full = np.array([True, False]*5)
        corr = np.repeat([-.4, -.15, 0., .15, .4], 2)
        y = sign_score(full, ~full, np.zeros_like(full), np.ones(10), np.ones(10),
                       corr, corr, corr)
        np.testing.assert_array_equal(y[0, :, 0], full)
        np.testing.assert_array_equal(y[1, :, 0], full | (corr > .15))
        for row in y[2:]:
            np.testing.assert_array_equal(row[:, 0], (full & (corr >= -.15)) | (corr > .15))

    def test_no_addition_on_full(self):
        active = np.ones((3, 2), bool)
        x = np.ones((2, 3))
        y = score(x*.4, active, np.ones(2), x, x, np.zeros(2), np.zeros(2))
        np.testing.assert_array_equal(y[:, :, 2:], 0.)
