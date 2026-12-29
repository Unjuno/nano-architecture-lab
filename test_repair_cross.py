"""Projection geometry, clipping reversal, and an independent history calculation."""
import unittest

import numpy as np
from scipy.optimize import minimize

from examples.clipped_projection import run
from measured_moments import trial as original
from moment_projection import project
from repair_cross import FIELDS, metrics, trial
from tools import verify_repair_cross as reference


class ProjectionTest(unittest.TestCase):
    def test_null_and_range_parts_are_separate(self):
        m = np.diag([4., 1., 0.])
        q = np.array([[1., 0., 3.], [3., 0., 0.], [0., .3, 0.]])
        info = project(m, q, .5)
        np.testing.assert_allclose(info.feasible, [[1., 0., 0.], [2., 0., 0.], [0., .3, 0.]],
                                   atol=3.e-15, rtol=0.)
        np.testing.assert_allclose(info.removed_energy, [36., 0., 0.], atol=1.e-14)
        np.testing.assert_array_equal(info.in_range, q*[1., 1., 0.])
        self.assertEqual(info.multiplier[0], 0.)
        self.assertGreater(info.multiplier[1], 0.)
        self.assertEqual(info.multiplier[2], 0.)
        np.testing.assert_array_equal(info.rank, [2, 2, 2])
        # The noisy bound alone may leave a component in the null space.
        self.assertGreater(info.radial[0, 2], 0.)

    def test_zero_and_unmodified_full_rank(self):
        q = np.array([.25, -.5])
        info = project(np.stack([np.zeros((2, 2)), np.eye(2)]), q, .03)
        np.testing.assert_array_equal(info.feasible, [np.zeros(2), q])
        np.testing.assert_array_equal(info.multiplier, np.zeros(2))
        self.assertAlmostEqual(info.removed_energy[0], q @ q/.03**2)
        self.assertEqual(info.rank[0], 0)

    def test_ellipsoid_solution_matches_a_constrained_optimizer(self):
        rng = np.random.default_rng(771)
        for rank in (1, 2, 3):
            factor = rng.normal(size=(3, rank))
            gram = factor @ factor.T
            q = 2.*rng.normal(size=3)
            sigma = .3
            inverse = np.linalg.inv(gram+sigma**2*np.eye(3))

            def cost(w):
                u = factor @ w-q
                return u @ inverse @ u

            direct = minimize(cost, np.zeros(rank), method='SLSQP',
                              jac=lambda w: 2.*factor.T @ inverse @ (factor @ w-q),
                              constraints={'type': 'ineq', 'fun': lambda w: 1.-w@w,
                                           'jac': lambda w: -2.*w},
                              options={'ftol': 1.e-12, 'maxiter': 300})
            self.assertTrue(direct.success, direct.message)
            p = project(gram, q, sigma).feasible
            np.testing.assert_allclose(p, factor @ direct.x, rtol=0., atol=1.e-6)
            self.assertGreater(np.linalg.eigvalsh(gram-np.outer(p, p))[0], -1.e-12)

    def test_projection_inequality_and_invariance_under_rotation(self):
        rng = np.random.default_rng(772)
        factor = rng.normal(size=(30, 5, 3))
        gram = factor @ factor.swapaxes(1, 2)
        truth = (factor @ np.array([.4, -.5, .4]))
        q = rng.normal(size=truth.shape)
        rotation, _ = np.linalg.qr(rng.normal(size=(5, 5)))
        for sigma in (.03, .3, 1.):
            answer = project(gram, q, sigma)
            z = answer.feasible
            check = project(rotation.T @ gram @ rotation, q @ rotation, sigma)
            np.testing.assert_allclose(check.feasible, z @ rotation, atol=1.e-10, rtol=0.)
            v = gram+sigma**2*np.eye(5)

            def size(x):
                return np.sum(x*np.linalg.solve(v, x[..., None])[..., 0], -1)

            self.assertTrue((size(q-truth) >= size(z-truth)+size(q-z)-1.e-9).all())
            reduced = size(answer.in_range-truth)
            np.testing.assert_allclose(size(q-truth)-reduced, answer.removed_energy,
                                       rtol=1.e-10, atol=1.e-10)
            self.assertTrue((reduced >= size(z-truth)-1.e-10).all())
            self.assertTrue((size(q-truth) >= size(answer.radial-truth)-1.e-10).all())

    def test_clipping_can_reverse_the_inequality(self):
        code, raw, clipped = run()
        np.testing.assert_allclose(code, [2/1.01, 1/1.01])
        self.assertGreater(raw[0], raw[1])
        self.assertLess(clipped[0], clipped[1])

    def test_invalid_inputs(self):
        for gram, q, s in [(np.eye(2), [1.], .3), ([[np.nan]], [0.], .1),
                           ([[1.]], [np.inf], .2), ([[-.01]], [1.], .03),
                           ([[1., 1.], [0., 1.]], [0., 1.], .3),
                           (np.eye(2), np.ones(2), 0.), ([[]], [], .1),
                           ([[1.]], [1.], np.nan), ([[1.]], [1.], [.3])]:
            with self.assertRaises(ValueError):
                project(gram, q, s)

    def test_panel_history_and_repeated_arms(self):
        seeds = range(778, 781)
        data = trial(seeds)
        expected = reference.trial(seeds)
        np.testing.assert_allclose(data, expected, atol=1.e-8, rtol=0.)
        first = original(seeds)
        for name, i in [('loss_U', 2), ('loss_X', 3), ('loss_O', 0), ('risk_X', 10)]:
            np.testing.assert_allclose(data[..., FIELDS.index(name)], first[..., i],
                                       rtol=0., atol=1.e-10)
        a, b = metrics(data)
        self.assertEqual((len(a), len(b)), (176, 1360))
        for here, there in zip((a, b), reference.summaries(expected), strict=True):
            self.assertEqual(list(here), list(there))
            np.testing.assert_allclose(np.array(list(here.values())), np.array(list(there.values())),
                                       rtol=0., atol=1.e-8)
        with self.assertRaises(ValueError):
            metrics(data[..., :-1])

    def test_key_span_gives_null_cost_without_later_values_or_writing_rates(self):
        from tools.verify_null_cost import sample
        seeds = range(774, 779)
        by_keys = sample(seeds)
        full = trial(seeds, widths=(4,))[:, 0]
        for j in (0, 1):
            for h, sigma in enumerate((.03, .3)):
                np.testing.assert_array_equal(full[:, j, h, :, FIELDS.index('rank')], by_keys[..., 0])
                np.testing.assert_allclose(full[:, j, h, :, FIELDS.index('null_cost')],
                                           by_keys[..., 1]/sigma**2, atol=1.e-8, rtol=0.)

    def test_span_accepts_repeated_keys_but_omits_zero_writes(self):
        from tools.verify_null_cost import null_energy
        mark = np.array([[1.], [0.], [0.]])
        keys = np.array([[0., 1., 0.], [0., -1., 0.]])
        prior = np.array([.5, .25, 1.])
        rank, energy = null_energy(mark, prior, keys, .75)
        self.assertEqual(rank, 2)
        self.assertAlmostEqual(energy, .75**2)
        rank, energy = null_energy(mark, prior, keys[:0], .75)
        self.assertEqual(rank, 1)
        self.assertAlmostEqual(energy, .75**2*(1.+.25**2))
