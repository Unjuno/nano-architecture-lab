"""Verify the split identities, unit-response boundary and regret certificate."""
import unittest

import numpy as np

from examples.noise_budget import example
from examples.noise_location_demo import closed_form, compare
from gate_profile import Profile
from noise_location import Choice, Location
from noise_partition import TEST, metrics, trial
from noise_regret import trial as old_trial
from query_moments import Archive, StateMoments
from terminal_cost import quadratic
from tools import verify_noise_partition as reference
from trace_read import dot


def problem():
    rng = np.random.default_rng(253)
    n, d, p = 14, 4, 9
    states = rng.normal(size=(n, d, p))
    states[..., -1] = 0.
    keys = rng.normal(size=(n, p, d))
    keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
    old = keys[:, :-1].transpose(0, 2, 1) @ np.eye(p)[:-1]
    state = StateMoments(states @ states.transpose(0, 2, 1), states[:, :, -2])
    archive = Archive(old @ old.transpose(0, 2, 1), states @ old.transpose(0, 2, 1),
                      old[:, :, -2], p-1)
    return Profile.create(state, archive, keys[:, -1], keys[:, 0], alpha=.85, corr=.4)


class NoisePartitionTests(unittest.TestCase):
    def test_two_dimensional_switch_and_exact_optimum(self):
        model = Location.create(example())
        self.assertAlmostEqual(model.crossing(), .6)
        grid = np.r_[np.linspace(0., 1., 91), .6, np.sqrt(273.)/17.]
        best, limited = model.optima(grid, bounded=True)
        np.testing.assert_allclose([best.gate, best.response], closed_form(grid),
                                   atol=1.e-10, rtol=0.)
        self.assertTrue(np.all(best.response[grid < .6] > 1.))
        self.assertTrue(np.all(best.response[grid > .6] < 1.))
        np.testing.assert_allclose(limited.response[grid < .6], 1., atol=1.e-11)
        np.testing.assert_allclose(limited.gate[grid < .6], .5, atol=1.e-11)
        np.testing.assert_allclose(limited.response[grid > .6], best.response[grid > .6])
        self.assertAlmostEqual(compare()[0, -1], .125)
        self.assertAlmostEqual(compare()[-1, 2], 8./17.)
        for bad in (-.1, np.nan, 1.01, np.inf):
            with self.assertRaises(ValueError):
                closed_form(bad)
            with self.assertRaises(ValueError):
                model.optima(bad)
            with self.assertRaises(ValueError):
                model.choose_write(bad, .5)
        for bad in (0., -.2, np.nan, np.inf, [1., 1.]):
            with self.assertRaises(ValueError):
                Location.create(example(), bad)
        with self.assertRaises(ValueError):
            Location.create(example()._replace(leverage=np.array(0.)))

    def test_clean_limit_and_direction_identity(self):
        p = problem()
        for total in (.09, 1., 2.):
            loc = Location.create(p, total)
            a, b = loc.optima(0., bounded=True)
            y, restricted, z = p.optima(np.sqrt(total))
            np.testing.assert_allclose(a.gate, y, atol=1.e-10)
            np.testing.assert_allclose(b.gate, restricted, atol=1.e-10)
            np.testing.assert_allclose(loc.direction(b), z, atol=1.e-10)
            for w in (0., .3*total, total):
                gates = np.linspace(0., 1., 31)[:, None]
                action = loc.choose_write(gates, w)
                direction = loc.direction(action)
                expected = p.direction(gates)*action.scale[..., None]
                np.testing.assert_allclose(direction, expected, rtol=0., atol=1.e-10)
                np.testing.assert_allclose(dot(p.cost.anchor, direction), 0., atol=1.e-10)
                t = dot(direction, p.cost.key)
                np.testing.assert_allclose(action.response, t, atol=1.e-10)
                # Compute both noise terms without using the profiled expression.
                now, old = loc.parts(action, w)
                direct = p.latest(direction, gates, np.sqrt(total-w))+w*(gates*t)**2
                past = p.old_excess(direction)+w*quadratic(direction, p.cost.gram)+total-w
                np.testing.assert_allclose(now, direct, atol=1.e-10)
                np.testing.assert_allclose(old, past, atol=1.e-10)
                mix = (1.-w/total)*loc.value(action, 0.)+w/total*loc.value(action, total)
                np.testing.assert_allclose(now+old, mix, rtol=0., atol=1.e-10)

    def test_all_stationary_candidates_against_grid(self):
        p = problem()
        loc = Location.create(p)
        w = np.linspace(0., 1., 17)[:, None]
        free, capped = loc.optima(w, bounded=True)
        t = free.response
        self.assertFalse(np.any((abs(t[:-1]) < 1.-1.e-8) & (abs(t[1:]) > 1.+1.e-8)))
        grid = np.linspace(0., 1., 1201)[:, None, None]
        joint = loc.choose_write(grid, w)
        self.assertTrue(np.all(loc.value(free, w) <= loc.value(joint, w).min(0)+1.e-9))
        limited = Choice(loc.choose_gate(grid, w), grid, joint.scale)
        self.assertTrue(np.all(loc.value(capped, w) <= loc.value(limited, w).min(0)+1.e-9))
        self.assertTrue(np.all(loc.value(free, w) <= loc.value(capped, w)+1.e-9))
        # No decision made here relies solely on a local derivative.
        boundary = loc.crossing()
        for value in (0., .4, 1.):
            u = np.ones_like(boundary)
            np.testing.assert_allclose(loc.choose_gate(u, value), .5)
            def restricted(t):
                return loc.value(Choice(np.full_like(t, .5), t, loc.split(value)[0]), value)
            step = 1.e-5
            derivative = (restricted(u+step)-restricted(u-step))/(2.*step)
            expected = 2.*(value-boundary)*(1./p.leverage+.25)
            np.testing.assert_allclose(derivative, expected, rtol=0., atol=1.e-8)

    def test_minimum_worst_regret_has_an_independent_lower_bound(self):
        loc = Location.create(example())
        choice, supporting, worst = loc.minimax()
        self.assertAlmostEqual(supporting, .550967653, places=8)
        self.assertAlmostEqual(worst, .108070470, places=8)
        def exact(w):
            y, t = closed_form(w)
            return (1.-y*t)**2+(1.+w)*t*t/16.+y*y*(w*t*t+1.-w)+1.-w
        bound = exact(supporting)-(1.-supporting)*exact(0.)-supporting*exact(1.)
        self.assertAlmostEqual(bound, worst, places=10)
        curve = np.linspace(0., 1., 501)
        regret = loc.value(choice, curve)-exact(curve)
        self.assertLessEqual(regret.max(), bound+1.e-10)
        np.testing.assert_allclose(regret[[0, -1]], bound, rtol=0., atol=1.e-10)

    def test_prior_controls_and_full_history_check(self):
        self.assertEqual(TEST, reference.SEEDS)
        seeds = range(1440, 1444)
        panel, bounds = trial(seeds)
        old, _ = old_trial(seeds)
        for here, there in ((0, 2), (2, 1)):
            np.testing.assert_allclose(panel[:, :, 0, here][..., [0, 3, 4]],
                                       old[:, :, 3, there], atol=1.e-10, rtol=0.)
        other = reference.trial(seeds)
        for a, b in zip((panel, bounds), other, strict=True):
            np.testing.assert_allclose(a, b, rtol=0., atol=1.e-9)
        for a, b, n in zip(metrics(panel, bounds), reference.summaries(*other), (176, 888), strict=True):
            self.assertEqual(len(a), n)
            self.assertEqual(list(a), list(b))
            np.testing.assert_allclose(np.stack(list(a.values())), np.stack(list(b.values())),
                                       rtol=0., atol=1.e-9)
        with self.assertRaises(ValueError):
            metrics(panel[:, :2], bounds)
        with self.assertRaises(ValueError):
            metrics(panel, bounds[:-1])
