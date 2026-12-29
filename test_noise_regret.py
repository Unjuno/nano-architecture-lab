"""Calibrated joint gates, interval regret and the independent response-based check."""
import unittest

import numpy as np

from examples.noise_budget import compare, example
from gate_profile import Profile
from joint_terminal import trial as previous
from noise_choice import best, estimate, robust
from noise_regret import TEST, metrics, trial
from query_moments import Archive, StateMoments
from tools import verify_noise_regret as reference


class NoiseRegretTests(unittest.TestCase):
    def test_two_observations_cancel_the_signal(self):
        rng = np.random.default_rng(251)
        a, b, signal = rng.normal(size=(3, 5000, 8, 4))
        single, large = estimate(a/2., b/2.)
        actual = estimate(signal+a/2., signal+b/2.)
        np.testing.assert_allclose(actual[0], single, atol=1.e-13)
        np.testing.assert_allclose(actual[1], large, atol=1.e-13)
        self.assertAlmostEqual(single.mean(), 1., delta=.04)
        self.assertAlmostEqual(large.mean(), 1., delta=.01)
        self.assertAlmostEqual(single.var(), .5, delta=.06)
        self.assertAlmostEqual(large.var(), 1/16., delta=.005)
        unchanged = estimate(a, a)
        self.assertFalse(np.any(unchanged))
        changed = a.copy()
        changed[:, 1:] *= 5.
        np.testing.assert_array_equal(estimate(changed, b)[0], estimate(a, b)[0])
        with self.assertRaises(ValueError):
            estimate(a, a[:, 0])
        with self.assertRaises(ValueError):
            estimate(a, a*np.inf)
        with self.assertRaises(ValueError):
            estimate(np.ones((1, 0)), np.ones((1, 0)))

    def test_exact_solution_for_the_zero_prior_example(self):
        model = example()
        for left, right in ((4/17, 4.), (.3, 1.), (1., 3.), (1.25, 1.26)):
            table = compare(left, right)
            middle = (left+right)/2.
            self.assertAlmostEqual(table[2, 0], np.sqrt((4./middle-1.)/16.), places=11)
            self.assertAlmostEqual(table[2, 2], table[2, 3], places=11)
            self.assertAlmostEqual(table[2, 4], (right-left)**2/(8.*(right+left)), places=11)
            self.assertAlmostEqual(table[2, 4], np.min(table[:, 4]), places=11)
        self.assertAlmostEqual(robust(model, 0., 0.), 1.)
        self.assertAlmostEqual(robust(model, 25., 49.), 0.)
        self.assertAlmostEqual(robust(model, .4, .4), best(model, .4))
        for bounds in ((0., -1.), (-1., .2), (2., 1.), (np.nan, 1.), (.4, np.inf)):
            with self.assertRaises(ValueError):
                robust(model, *bounds)
        with self.assertRaises(ValueError):
            best(model, [-.1, 1.])
        with self.assertRaises(ValueError):
            compare(.1, 1.)

    def test_minimax_against_a_dense_grid_and_interval_projection(self):
        rng = np.random.default_rng(308)
        n, d, p = 32, 4, 10
        x = rng.normal(size=(n, d, p))
        x[:, :, -1] = 0.
        keys = rng.normal(size=(n, p, d))
        keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
        old = keys[:, :-1].transpose(0, 2, 1) @ np.eye(p)[:-1]
        state = StateMoments(x @ x.transpose(0, 2, 1), x[..., -2])
        history = Archive(old @ old.transpose(0, 2, 1), x @ old.transpose(0, 2, 1),
                          old[..., -2], p-1)
        model = Profile.create(state, history, keys[:, -1], keys[:, 0], alpha=.91, corr=.4)
        low, high = .09, 1.
        left, right = best(model, low), best(model, high)
        base = model.value(left, .3)
        end = model.value(right, 1.)

        def worst(y):
            return np.maximum(model.value(y, .3)-base, model.value(y, 1.)-end)

        selected = robust(model, low, high)
        grid = np.linspace(0., 1., 4001)[:, None]
        self.assertTrue(np.all(worst(selected) <= worst(grid).min(0)+1.e-10))
        widths = np.linspace(.3, 1., 15)[:, None]
        true = best(model, widths**2)
        regret = model.value(selected, widths)-model.value(true, widths)
        np.testing.assert_allclose(regret.max(0), worst(selected), atol=1.e-10)
        for assumed, clipped in ((.01, left), (4., right)):
            raw = best(model, assumed)
            self.assertTrue(np.all(model.value(clipped, widths) <= model.value(raw, widths)+1.e-10))

    def test_controls_match_250_and_independent_solver(self):
        self.assertEqual(TEST, reference.SEEDS)
        seeds = range(1244, 1248)
        panel, estimates = trial(seeds)
        old = previous(seeds)
        for i, j in ((1, 1), (3, 2)):
            for here, there in ((0, 3), (1, 4), (2, 6)):
                earlier = old[:, :, 1, j, there][..., [0, 3, 4]]
                np.testing.assert_allclose(panel[:, :, i, here], earlier, atol=1.e-11, rtol=0.)
        check = reference.trial(seeds)
        for x, y in zip((panel, estimates), check, strict=True):
            np.testing.assert_allclose(x, y, atol=1.e-9, rtol=0.)
        for a, b, n in zip(metrics(panel, estimates), reference.summaries(*check),
                           (188, 572), strict=True):
            self.assertEqual(len(a), n)
            self.assertEqual(list(a), list(b))
            np.testing.assert_allclose(np.asarray(list(a.values()), float),
                                       np.asarray(list(b.values()), float), atol=1.e-9, rtol=0.)
        with self.assertRaises(ValueError):
            metrics(panel[:, :2], estimates)
        with self.assertRaises(ValueError):
            metrics(panel, estimates[:-1])
