"""Optimal joint write and read gates, bounds and independent response search."""
import unittest

import numpy as np

from compression_time import trial as earlier
from examples.joint_gate import run
from gate_profile import Profile, candidates
from joint_terminal import TEST, metrics, trial
from query_moments import Archive, StateMoments
from tools import verify_joint_terminal as reference


class JointTerminalTest(unittest.TestCase):
    def test_zero_prior_closed_form_and_strict_overshoot(self):
        sigma = np.array([0., .01, 4/17, 2.-np.sqrt(3.), .30, .5, 1., 2., 3.,
                          2.+np.sqrt(3.), 3.9, 4., 5.])
        y, t, loss, c, z, limited = run(sigma)
        x = np.divide(4., sigma, out=np.full_like(sigma, np.inf), where=sigma > 0.)
        expected = np.sqrt(np.clip((x-1.)/16., 0., 1.))
        np.testing.assert_allclose(y, expected, rtol=0., atol=1.e-12)
        np.testing.assert_allclose(t, y/(1./16.+y*y), rtol=0., atol=1.e-12)
        np.testing.assert_allclose(loss, 1./(1.+16*y*y)+(sigma*y)**2, rtol=0., atol=1.e-12)
        np.testing.assert_allclose(z, np.minimum(1., t), rtol=0., atol=1.e-12)
        np.testing.assert_allclose(c, np.where(t > 1., 1./(1.+sigma*sigma), y), atol=1.e-12)
        self.assertTrue(np.all(limited+1.e-13 >= loss))
        self.assertAlmostEqual(t[6], np.sqrt(3.))
        self.assertAlmostEqual(loss[6], 7/16)
        self.assertAlmostEqual(limited[6], 9/16)
        self.assertAlmostEqual(t[7], 2.)
        self.assertAlmostEqual(t[-1], 0.)

    def test_gate_profile_bounds_all_directions_and_grid(self):
        rng = np.random.default_rng(250)
        n, d, p = 25, 4, 9
        x = rng.normal(size=(n, d, p))
        values = np.eye(p)
        k = rng.normal(size=(n, p, d))
        k /= np.linalg.norm(k, axis=-1, keepdims=True)
        old = k[:, :-1].transpose(0, 2, 1) @ values[:-1]
        state = StateMoments(x @ x.transpose(0, 2, 1), x @ values[-2])
        arc = Archive(old @ old.transpose(0, 2, 1), x @ old.transpose(0, 2, 1),
                      old @ values[-2], p-1)
        m, key = k[:, 0], k[:, -1]
        noise = np.array([0., .1, .5, 1., 10.])[:, None]
        model = Profile.create(state, arc, key, m, alpha=.9, corr=-.5)
        best, narrow, z = model.optima(noise)
        exact = model.value(best, noise)
        constrained = model.latest(z, narrow, noise)+model.old_excess(z)
        self.assertTrue(np.all(constrained+1.e-10 >= exact))
        self.assertTrue(np.all(abs(np.sum(z*m, -1)) < 1.e-12))
        self.assertTrue(np.all(abs(np.sum(z*key, -1)-.5) < .5+1.e-12))
        for y in np.linspace(0., 1., 101):
            self.assertTrue(np.all(model.value(y, noise) >= exact-1.e-10))
            direction = model.boundary(y)
            risk = model.latest(direction, model.gate(direction, noise), noise)
            self.assertTrue(np.all(risk+model.old_excess(direction) >= constrained-1.e-10))
            np.testing.assert_allclose(np.sum(key*direction, -1), y, atol=1.e-12)
        for target in (-.5, 0., .41, 1., 1.5):
            direction = model.boundary(target)
            for y in (0., .4, 1.):
                slack = model.latest(direction, y, noise)+model.old_excess(direction)
                self.assertTrue(np.all(slack+1.e-10 >= model.value(y, noise)))

    def test_polynomial_and_invalid_inputs(self):
        rows = np.zeros((3, 6))
        rows[1, :2] = [-.25, 1.]
        rows[2, :3] = [.125, -.75, 1.]
        points = candidates(rows)
        for x in (0., 1.):
            self.assertTrue((points == x).any(-1).all())
        self.assertTrue(np.any(np.isclose(points[1], .25)))
        self.assertTrue(np.any(np.isclose(points[2], .5)))
        x, m = np.eye(2)
        state = StateMoments.empty(2)
        arc = Archive(np.eye(2), state.gram, x, 2)
        model = Profile.create(state, arc, x, m, alpha=1., corr=0.)
        with self.assertRaises(ValueError):
            model.optima(-.1)
        with self.assertRaises(ValueError):
            model.direction(1.01)
        with self.assertRaises(ValueError):
            Profile.create(state, arc._replace(gram=np.diag([0., 1.])), x, m, alpha=1., corr=0.)
        with self.assertRaises(ValueError):
            Profile.create(state, arc, m, m, alpha=1., corr=0.).boundary(1.)

    def test_experiment_248_controls_and_independent_response_solver(self):
        self.assertEqual(TEST, reference.SEEDS)
        seeds = range(1188, 1192)
        x = trial(seeds)
        y = reference.trial(seeds)
        np.testing.assert_allclose(x, y, atol=1.e-9, rtol=0.)
        previous, _ = earlier(seeds)
        for i, j, k in ((0, 0, 0), (0, 2, 2), (1, 0, 10), (1, 2, 11)):
            np.testing.assert_allclose(x[:, :, i, 0, j, 0], previous[:, :, k, 3], atol=1.e-11)
        for a, b, n in zip(metrics(x), reference.summaries(y), (264, 1096), strict=True):
            self.assertEqual(len(a), n)
            self.assertEqual(list(a), list(b))
            np.testing.assert_allclose(np.asarray(list(a.values()), float),
                                       np.asarray(list(b.values()), float), atol=1.e-9, rtol=0.)
        with self.assertRaises(ValueError):
            metrics(x[:, :, :, :2])
