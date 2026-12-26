import unittest

import numpy as np

from age_adapt import estimates
from age_gate import age_gate, prefixes
from key_pairs import estimate, local_gate, streams


class KeyPairTests(unittest.TestCase):
    def test_geometry_and_lag(self):
        for dim in (5, 15):
            for rho, keys in streams(dim, 28400, batch=128):
                k = keys[:, 1:]
                np.testing.assert_allclose(np.linalg.norm(k, axis=-1), 1.)
                np.testing.assert_allclose((keys[:, :1]*k).sum(-1), 0., atol=1e-14)
                self.assertEqual(np.linalg.matrix_rank(k[0]), dim)
                if rho is not None:
                    np.testing.assert_allclose((k[:, ::2]*k[:, 1::2]).sum(-1), rho)
                lag2 = (k[:, :-2]*k[:, 2:]).sum(-1)
                self.assertAlmostEqual((lag2**2).mean(), 1/dim, delta=.01)

    def test_same_estimator_as_previous_experiment(self):
        for _, keys in streams(15, 28401):
            reference = dict(estimates(keys))
            for length in (8, 16, 32, 64):
                np.testing.assert_allclose(estimate(keys[:, 1:length+1], 1),
                                           reference[length])

    def test_retained_coefficient_after_pair(self):
        for rho, keys in streams(15, 28402):
            if rho is not None:
                for n, _, signal in prefixes(keys, (2, 8, 16, 32)):
                    np.testing.assert_allclose(signal[:, n-1], 1-rho**2)
                    np.testing.assert_allclose(signal[:, n], 1.)

    def test_local_gate_no_future_or_pair_labels(self):
        keys = next(streams(15, 28403))[1][:, 1:9].copy()
        keys[:, 1] = keys[:, 0]
        dim = estimate(keys, 2)
        gate = age_gate(np.arange(8)[::-1], dim[:, None])
        adjusted = local_gate(keys, dim, gate)
        np.testing.assert_allclose(adjusted[:, 0], 0., atol=1e-14)
        np.testing.assert_array_equal(adjusted[:, -1], 1.)
        self.assertTrue(np.all((adjusted >= 0.) & (adjusted <= 1.)))
        keys[:, 3:] = keys[:, :1]
        changed = local_gate(keys, dim, gate)
        np.testing.assert_allclose(changed[:, :2], adjusted[:, :2])
