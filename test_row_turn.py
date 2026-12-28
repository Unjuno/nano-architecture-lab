from importlib.util import find_spec
import unittest

import numpy as np

from examples.turning_row import example
from lab import unit, write_with_prediction
from moving_row import dot, peak_rate, rotation, tangent_cdf
import row_turn


class RowTurnTest(unittest.TestCase):
    def test_deterministic_reversal_and_rank_loss(self):
        data = list(example())
        self.assertAlmostEqual(data[1][1], .995*(1.-.995/1.595))
        self.assertGreater(data[1][1], 0.)
        self.assertAlmostEqual(data[1][2], 1.)
        self.assertAlmostEqual(data[2][1], 0.)
        self.assertAlmostEqual(data[2][2], .64)
        self.assertLess(data[2][2], data[0][2])
        state = np.eye(2, 3)
        axis = rotation(state, np.array([1., 0.]))
        self.assertEqual(axis.loss(state[0], -state[0], alpha=1., beta=.5), 1.)
        self.assertEqual(axis.loss(state[0], -state[0], alpha=1., beta=1.), 0.)

    def test_any_old_row_matches_new_least_squares(self):
        rng = np.random.default_rng(7)
        for d, p in [(2, 4), (3, 4), (9, 16), (16, 25)]:
            state = rng.normal(size=(13, d, p))
            targets = unit((rng.normal(size=(13, 1, d)) @ state)[:, 0])
            k, v = [unit(rng.normal(size=(13, w))) for w in (d, p)]
            section = rotation(state, k)
            np.testing.assert_allclose((state @ section.axis[..., None])[..., 0],
                                       section.scale[:, None]*k, atol=2e-14, rtol=0.)
            for a, b in ((.99, 0.), (.5, .15), (1., .75), (.95, 1.)):
                updated = write_with_prediction(state, k, v, alpha=a, beta=b)[0]
                expected = [np.linalg.lstsq(y.T, h, rcond=None)[1].item()
                            for y, h in zip(updated, targets, strict=True)]
                actual = section.loss(targets, v, alpha=a, beta=b)
                np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=0.)

    def test_reversal_boundary_when_the_tangent_is_reflected(self):
        rng = np.random.default_rng(71)
        d, p, n = 5, 13, 80
        state = np.broadcast_to(np.eye(d, p), (n, d, p))
        target = state[:, 0]
        for alpha, alignment in ((.5, .4), (.9, .75), (.995, .93)):
            key = np.zeros((n, d))
            key[:, :2] = [alignment, np.sqrt(1.-alignment**2)]
            frame = rotation(state, key)
            r = -alpha/(2.*alignment)
            self.assertAlmostEqual(peak_rate(alignment, r, alpha=alpha), 2./3.)
            probability = frame.full_worse_probability(alignment, r, alpha=alpha)
            np.testing.assert_allclose(probability, .5, rtol=0., atol=2e-15)
            v = np.column_stack([np.full(n, r), np.sqrt(1.-r*r)*unit(rng.normal(size=(n, p-1)))])
            reflected = v.copy()
            reflected[:, 1] *= -1.
            full = frame.loss(target, v, alpha=alpha, beta=1.)
            half = frame.loss(target, reflected, alpha=alpha, beta=.5)
            np.testing.assert_allclose(full, half, atol=2e-15, rtol=0.)
            np.testing.assert_array_equal(full > frame.loss(target, v, alpha=alpha, beta=.5),
                                          dot(frame.axis, v) > -alpha*.5)

    def test_degenerate_directions_and_invalid_dimensions(self):
        turn = rotation(np.eye(4, 8), np.eye(4)[0])
        self.assertEqual(turn.full_worse_probability(0., -.5, alpha=1.), 0.)
        self.assertEqual(turn.full_worse_probability(1., .1, alpha=1.), 1.)
        self.assertEqual(turn.full_worse_probability(1., -.5, alpha=1.), 0.)
        with self.assertRaises(ValueError):
            rotation(np.eye(4), np.eye(4)[0])
        with self.assertRaises(ValueError):
            rotation(np.zeros((4, 8)), np.eye(4)[0])
        with self.assertRaises(ValueError):
            rotation(np.eye(4, 8), np.ones(4))
        with self.assertRaises(ValueError):
            turn.full_worse_probability(.93, 1., alpha=.995)
        with self.assertRaises(ValueError):
            tangent_cdf(2, 0.)

    def test_closed_form_tangent_cdf(self):
        x = np.linspace(-1., 1., 41)
        np.testing.assert_allclose(tangent_cdf(3, x), .5+np.arcsin(x)/np.pi, atol=1e-14)
        np.testing.assert_allclose(tangent_cdf(4, x), (x+1.)/2., atol=1e-14)
        np.testing.assert_allclose(tangent_cdf(6, x), .5+.75*x-.25*x**3, atol=1e-14)

    @unittest.skipUnless(find_spec('scipy'), 'SciPy required for independent check')
    def test_each_gate_and_probability_against_direct_evaluation(self):
        from scipy.special import betainc
        from tools import verify_row_turn as check
        for p in [5, 17, 24, 64, 257]:
            x = np.linspace(-1.1, 1.1, 300)
            reference = betainc(p/2-1., p/2-1., np.clip((1.+x)/2., 0., 1.))
            np.testing.assert_allclose(tangent_cdf(p, x), reference, atol=1e-14, rtol=0.)
        seeds = range(338, 345)
        x, y = row_turn.trial(seeds), check.trial(seeds)
        np.testing.assert_allclose(x, y, atol=1e-12, rtol=0.)
        m = row_turn.metrics(x)
        self.assertEqual(tuple(map(len, m)), (84, 135))
        for first, second in zip(m, check.summaries(y), strict=True):
            self.assertEqual(list(first), list(second))
            np.testing.assert_allclose(list(first.values()), list(second.values()), atol=1e-12, rtol=0.)

    def test_shared_innovation_at_each_peak_cancels_the_negative_correlation(self):
        """Post-analysis identity from experiment 227, tested by direct least squares."""
        rng = np.random.default_rng(1227)
        for alpha, a in ((.9, .5), (.995, .93), (1., .8)):
            n, d, p = 12, 5, 9
            old = rng.normal(size=(n, d, p))
            h, xi = [unit(rng.normal(size=(n, p))) for _ in range(2)]
            xi = unit(xi-dot(xi, h)[:, None]*h)
            marked = unit(rng.normal(size=(n, d)))
            state = write_with_prediction(old, marked, h, alpha=.995, beta=1.)[0]
            tangent = rng.normal(size=marked.shape)
            k = a*marked+np.sqrt(1.-a*a)*unit(tangent-dot(tangent, marked)[:, None]*marked)
            turn = rotation(state, k)
            z = turn.outside(xi)
            expected = dot(turn.axis, h)**2*dot(z, z)/(dot(turn.axis, xi)**2+dot(z, z))
            for r in (-.95, -.6, -.3, -.01):
                v = r*h+np.sqrt(1.-r*r)*xi
                rate = peak_rate(a, r, alpha=alpha)
                updated = write_with_prediction(state, k, v, alpha=alpha, beta=rate)[0]
                actual = [np.linalg.lstsq(m.T, target, rcond=None)[1].item()
                          for m, target in zip(updated, h, strict=True)]
                np.testing.assert_allclose(actual, expected, rtol=0., atol=1.e-13)
