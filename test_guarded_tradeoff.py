from importlib.util import find_spec
import unittest

import numpy as np

from guarded_write import capped, metric, optimal, step
import guarded_tradeoff as study
from lab import unit


class GuardTest(unittest.TestCase):
    def test_collision_has_no_exact_direction(self):
        x = unit(np.random.default_rng(30).normal(size=(3, 16)))
        for k in [x, -x]:
            with self.assertRaises(ValueError):
                capped(k, x, None)
            np.testing.assert_array_equal(capped(k, x), 0.)
            np.testing.assert_allclose(optimal(k, x), 0., atol=1.e-14, rtol=0.)

    def test_exact_and_norm_limited_writes(self):
        rng = np.random.default_rng(231)
        x = unit(rng.normal(size=(100, 7)))
        y = unit(rng.normal(size=(100, 7)))
        t = np.sqrt(1.-np.sum(x*y, 1)**2)
        for limit in [0., .25, 1., 2., None]:
            direction = capped(y, x, limit)
            length = np.minimum(1./t, limit if limit is not None else np.inf)
            np.testing.assert_allclose(np.linalg.norm(direction, axis=-1), length, atol=1e-13, rtol=0.)
            np.testing.assert_allclose(np.sum(direction*x, 1), 0., atol=1e-14, rtol=0.)
            np.testing.assert_allclose(np.sum(direction*y, 1), length*t, atol=1e-13, rtol=0.)
        exact = capped(y, x, None)
        self.assertTrue((np.linalg.norm(exact, axis=1) >= 1.).all())

    def test_iso_and_history_limits(self):
        rng = np.random.default_rng(72)
        y, m = [unit(rng.normal(size=(20, 8))) for _ in range(2)]
        x = rng.normal(size=(20, 8, 23))
        centered = metric(x)
        np.testing.assert_allclose(np.trace(centered, axis1=1, axis2=2), 1., atol=1e-14, rtol=0.)
        np.testing.assert_allclose(metric(-2.*x), centered, rtol=0., atol=1.e-14)
        for cost in [metric(x*0.), metric(x, shrink=1.)]:
            np.testing.assert_allclose(optimal(y, m), optimal(y, m, cost), rtol=0., atol=1.e-14)
        direction = optimal(y, m, centered)
        self.assertLess(np.linalg.norm(direction, axis=1).max(), np.sqrt(8.))
        np.testing.assert_allclose((m*direction).sum(1), 0., rtol=0., atol=1.e-14)

    def test_global_optimum_for_full_matrix_perturbations(self):
        rng = np.random.default_rng(110)
        n, d, p = 13, 8, 11
        state = rng.normal(size=(n, d, p))
        key = unit(rng.normal(size=(n, d)))
        anchor = unit(rng.normal(size=(n, d)))
        value = unit(rng.normal(size=(n, p)))
        cost = metric(rng.normal(size=(n, d, 8)))
        result = step(state, key, value, anchor, alpha=.995, cost=cost)
        prior = .995*state
        delta = result.state-prior
        np.testing.assert_allclose(result.prediction, (key[:, None] @ prior)[:, 0], atol=1e-14, rtol=0.)
        np.testing.assert_allclose(anchor[:, None] @ delta, 0., atol=1e-14, rtol=0.)

        def penalty(adjustment):
            change = (key[:, None] @ adjustment)[:, 0]
            return np.sum(change**2, 1)+np.sum((cost @ adjustment)*adjustment, (1, 2))

        def goal(update):
            target = (key[:, None] @ (prior+update))[:, 0]
            return np.sum((target-value)**2, 1)+np.sum((cost @ update)*update, (1, 2))

        for scale in [1.e-3, .1, 1.]:
            t = scale*rng.normal(size=state.shape)
            free = t-anchor[..., None]*(anchor[:, None] @ t)
            excess = goal(delta+free)-goal(delta)
            np.testing.assert_allclose(excess, penalty(free), atol=1.e-12, rtol=0.)
            self.assertTrue((excess > 0.).all())

    def test_input_guards(self):
        k = np.array([[1., 0.]])
        for bad in [k*0., k*float('nan'), k[0], np.ones((2, 2))]:
            with self.assertRaises(ValueError):
                optimal(k, bad)
        for wrong in [np.eye(2), np.zeros((1, 2, 2)), np.array([[[1., 1.], [0., 1.]]])]:
            with self.assertRaises(ValueError):
                optimal(k, k, wrong)
        with self.assertRaises(ValueError):
            capped(k, k, -.1)
        with self.assertRaises(ValueError):
            metric(np.ones(3))
        with self.assertRaises(ValueError):
            step(np.zeros((1, 2, 3)), k, k, k)

    @unittest.skipUnless(find_spec('scipy'), 'SciPy required for full history')
    def test_all_methods_and_summaries(self):
        from tools import verify_guarded_tradeoff as other
        seeds = range(327, 335)
        left, right = study.trial(seeds), other.trial(seeds)
        np.testing.assert_allclose(left, right, rtol=0., atol=1e-8)
        self.assertLess(left[:, :, 1:, 0].max(), 1.e-20)
        a = study.metrics(left)
        self.assertEqual(tuple(map(len, a)), (208, 392))
        for x, y in zip(a, other.summaries(right), strict=True):
            self.assertEqual(list(x), list(y))
            np.testing.assert_allclose(list(x.values()), list(y.values()), rtol=0., atol=1e-8)

    def test_two_row_example_and_near_collision(self):
        from examples.protected_pair import run
        for a in [.5, .93, .99, .9999]:
            results = run(a)
            self.assertEqual([k for k in results], ['normal', 'exact', 'limited', 'uniform'])
            self.assertAlmostEqual(results['normal'][0], 2.*a**2)
            self.assertAlmostEqual(results['exact'][2], 1./(1.-a*a))
            self.assertAlmostEqual(results['limited'][2], 1.)
            self.assertAlmostEqual(results['limited'][1], 2.*(1.-np.sqrt(1.-a*a))**2)
            self.assertLessEqual(results['uniform'][2], .5+1e-12)
            for name in ['exact', 'limited', 'uniform']:
                self.assertLess(results[name][0], 1.e-20)
