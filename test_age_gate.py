import unittest

import numpy as np

from age_adapt import estimates
from age_gate import age_gate, bounds, prefixes
from beta_schedule import moments, predict
from sequence import transfer


class AgeTests(unittest.TestCase):
    def test_power_interval_and_guard(self):
        for dim in (2, 5, 10, 15):
            for length in (1, 3, 7, 15, 31, 63, 129):
                rates = np.ones(length)
                age = np.arange(length)[::-1]
                s, lo, hi = bounds(age, dim)
                power, signal = moments(dim, rates)
                np.testing.assert_allclose(s, signal)
                self.assertTrue(np.all(power + .03**2 >= lo - 1e-12))
                self.assertTrue(np.all(power + .03**2 <= hi + 1e-12))
                gated = predict(dim, rates, gate=age_gate(age, dim))
                self.assertTrue(np.all(gated <= predict(dim, rates) + 1e-12))

    def test_minimax_equalizes_endpoint_regret(self):
        age = np.arange(1, 64)
        s, lo, hi = bounds(age)
        gate = age_gate(age, guarded=False)
        np.testing.assert_allclose(lo * (gate-s/lo)**2, hi * (gate-s/hi)**2,
                                   atol=1e-15)
        self.assertEqual(age_gate(0), 1.)

    def test_short_sequence_counterexample(self):
        rates = np.ones(3)
        age = np.array([2, 1, 0])
        baseline = predict(15, rates).mean()
        self.assertGreater(predict(15, rates, gate=age_gate(age, guarded=False)).mean(),
                           baseline)
        self.assertLess(predict(15, rates, gate=age_gate(age)).mean(), baseline)

    def test_prefix_matches_independent_reconstruction(self):
        rng = np.random.default_rng(28129)
        keys = rng.normal(size=(4, 16, 8))
        keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
        for length, power, signal in prefixes(keys, (3, 7, 15)):
            for i, seq in enumerate(keys[:, :length+1]):
                response = seq @ transfer(seq, np.ones(length+1))
                np.testing.assert_allclose(power[i], (response**2).sum(1) + .03**2)
                np.testing.assert_allclose(signal[i], np.diag(response))

    def test_estimator_uses_only_accepted_prefix(self):
        keys = np.eye(8)[None]
        changed = keys.copy()
        changed[:, 5:] = keys[:, 4:5]
        before = dict(estimates(keys))
        after = dict(estimates(changed))
        for i in range(1, 5):
            np.testing.assert_array_equal(before[i], after[i])
        self.assertAlmostEqual(after[7][0], 10 / (4/15 + 3))
        self.assertEqual(before[7][0], 15.)
