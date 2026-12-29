"""Checks of the zero-write limit and the subspace restrictions."""
import unittest

import numpy as np

from examples.support_jump import run
from null_routes import trial as previous
from support_limit import metrics, trial
from tools import verify_support_limit as reference
from write_support import project, restricted, span


class SupportLimitTest(unittest.TestCase):
    def test_noise_cost_and_one_sided_jump(self):
        before, after, ideal = run(0.)
        raw, clipped, _ = run(0., right=True)
        self.assertAlmostEqual(raw-before, ideal)
        self.assertAlmostEqual(ideal, 100.)
        self.assertGreater(clipped-after, 1.)
        self.assertLess(abs(run(1.e-5)[1]-clipped), 1.e-4)

    def test_repeated_and_zero_columns(self):
        mark = np.array([[1., 2.], [0., 0.], [0., 0.]])
        basis = span(mark, np.array([[0., 1., 0.], [0., -1., 0.]]))
        np.testing.assert_allclose(project(basis, np.array([1., .5, 2.])), [1., .5, 0.], atol=1.e-13)
        none = span(mark*0., np.empty((0, 3)))
        np.testing.assert_array_equal(restricted(np.eye(3), np.ones(3), none, .1), np.zeros(3))

    def test_solving_in_the_subspace_is_not_projecting_the_solution(self):
        a = np.array([[1., .6], [.6, 1.]])
        u = np.array([1., .2])
        sigma = .25
        basis = np.array([[1.], [0.]])
        matrix = a+sigma**2*np.eye(2)
        c = restricted(a, u, basis, sigma)
        f = project(basis, np.linalg.solve(matrix, u))
        self.assertGreater(np.linalg.norm(c-f), .1)
        self.assertAlmostEqual(c[0], 1./matrix[0, 0])
        self.assertAlmostEqual(c[1], 0.)
        self.assertLess(c @ matrix @ c-2.*u@c, f @ matrix @ f-2.*u@f)

    def test_invalid_inputs(self):
        for mark, keys in [(np.eye(3), np.eye(2)), (np.eye(3), np.array([np.nan]*3)),
                           (np.eye(2), [[np.nan, 1.]]), (np.eye(2), np.zeros((1, 2, 2)))]:
            with self.assertRaises(ValueError):
                span(mark, keys)
        with self.assertRaises(ValueError):
            restricted(np.eye(3), np.ones(3), np.eye(3), 0.)

    def test_reference_and_skip_control_of_experiment_243(self):
        seeds = range(970, 976)
        x, y = trial(seeds), reference.trial(seeds)
        np.testing.assert_allclose(x, y, atol=1.e-8, rtol=0.)
        old = previous(seeds)[:, :, 0]
        for j, k in ((0, 0), (2, 1), (3, 1), (4, 4), (5, 5), (6, 6)):
            np.testing.assert_allclose(x[:, :, 0, ..., j], old[..., k], atol=1.e-9, rtol=0.)
        for a, b, n in zip(metrics(x), reference.summaries(y), (152, 768), strict=True):
            self.assertEqual(len(a), n)
            self.assertEqual(list(a), list(b))
            np.testing.assert_allclose(list(a.values()), list(b.values()), atol=1.e-8, rtol=0.)
        with self.assertRaises(ValueError):
            metrics(x[..., :1])
