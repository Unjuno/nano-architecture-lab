"""Operator tests and independent checks of the adaptive write intervention."""
import unittest

import numpy as np

from bounded_write import limit_turn, step
from examples.amplifying_keys import ALPHA, MIN_GAIN, run
from guarded_sequence import trial as unrestricted
from guarded_write import metric, optimal
from lab import unit
from tools import verify_turn_limit as reference
from turn_limit import metrics, trial


class LimitTest(unittest.TestCase):
    def test_norm_and_saturation_by_full_svd(self):
        rng = np.random.default_rng(8682)
        for d in [2, 3, 8, 16]:
            k, m = [unit(rng.normal(size=(80, d))) for _ in range(2)]
            plane = np.eye(d)-m[..., None]*m[:, None]
            for alpha, rho in [(.995, .995), (.995, .9975), (.8, .9), (.9, 1.)]:
                z = optimal(k, m, metric(rng.normal(size=(80, d, 5))))
                result = limit_turn(k, m, z, alpha=alpha, rho=rho)
                new = result.direction
                operators = alpha*((np.eye(d)-new[:, :, None]*k[:, None]) @ plane)
                largest = np.linalg.svd(operators, compute_uv=False)[:, 0]
                self.assertTrue((largest <= rho+1.e-13).all())
                active = result.transverse > result.limit+1.e-12
                np.testing.assert_allclose(largest[active], rho, atol=1.e-13, rtol=0.)
                self.assertTrue((np.linalg.norm(new, axis=1) <= np.linalg.norm(z, axis=1)+1.e-13).all())
                np.testing.assert_allclose(np.sum(new*m, axis=1), 0., atol=1.e-13)
                np.testing.assert_allclose(np.sum((z-new)*k, axis=1), 0., atol=1.e-13)
                if active.any():
                    # Undoing 1% of any active clipping with slack must violate the cap.
                    if alpha < rho:
                        midway = .99*new+.01*z
                        bad = alpha*((np.eye(d)-midway[:, :, None]*k[:, None]) @ plane)
                        self.assertTrue((np.linalg.svd(bad[active], compute_uv=False)[:, 0] > rho).all())

    def test_current_response_and_online_update(self):
        rng = np.random.default_rng(121)
        m = unit(rng.normal(size=(10, 6)))
        states = rng.normal(size=(10, 6, 9))
        for k in (m, -m, unit(m+1.e-7*unit(rng.normal(size=m.shape))), unit(rng.normal(size=m.shape))):
            v = unit(rng.normal(size=(10, 9)))
            z = optimal(k, m, metric(states))
            full = .995*states+z[:, :, None]*(v[:, None]-.995*k[:, None] @ states)
            for rho in (.995, .9975, 1.):
                updated = step(states, k, v, m, rho=rho).state
                np.testing.assert_allclose(k[:, None] @ updated, k[:, None] @ full, rtol=0., atol=1.e-13)
                np.testing.assert_allclose(m[:, None] @ updated, .995*m[:, None] @ states, rtol=0., atol=1.e-13)

    def test_parameter_checks(self):
        k, m = np.eye(3)[:2, None]
        for alpha, rho in [(.9, .8), (0., .7), (.8, 1.1), (1.1, .999), (np.nan, 1.)]:
            with self.assertRaises(ValueError):
                limit_turn(k, m, k, alpha=alpha, rho=rho)
        for z in (m, k*1.01, k*-.1, k[:, :2], np.full_like(k, np.inf)):
            with self.assertRaises(ValueError):
                limit_turn(k, m, z, alpha=.995, rho=.999)
        with self.assertRaises(ValueError):
            step(np.zeros((1, 2, 1)), k, np.ones((1, 1)), m)

    def test_constructive_growth_and_64_digit_scalar_check(self):
        records = run()
        height = np.r_[ALPHA, records[:, 1]]
        self.assertTrue((height[1:] >= height[:-1]*MIN_GAIN).all())
        self.assertGreater(MIN_GAIN, 1.12)
        self.assertGreater(height[-1], 1.e16)
        self.assertLess(records[:, 2:].max(), 3.)
        np.testing.assert_allclose(height[1:], reference.scalar_path(128), rtol=1.e-13, atol=0.)

    def test_independent_queries_and_shared_baselines(self):
        seeds = range(220, 222)
        observed = trial(seeds)
        expected = reference.trial(seeds)
        np.testing.assert_allclose(observed, expected, rtol=0., atol=1.e-9)
        repeat = unrestricted(seeds)
        np.testing.assert_allclose(observed[:, :, :, [0, 3, 4], :3],
                                   repeat[:, :, :, [6, 3, 5], 1:4], rtol=0., atol=1.e-10)
        np.testing.assert_allclose(np.ptp(observed[:, :, 0, :3, 0], 2), 0., rtol=0., atol=1.e-12)
        for x, y, count in zip(metrics(observed), reference.summaries(expected), (96, 560), strict=True):
            self.assertEqual(len(x), count)
            self.assertEqual(list(x), list(y))
            np.testing.assert_allclose(list(x.values()), list(y.values()), rtol=0., atol=1.e-9)
        with self.assertRaises(ValueError):
            metrics(observed[:, :, :-1])
