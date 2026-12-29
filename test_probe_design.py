"""Signal cancellation, covariance identification and independent 254 calculations."""
import unittest

import numpy as np

from examples.contrast_design import attainable, worlds
from examples.noise_budget import example
from four_probes import SIGNS, contrasts, covariance, estimate
from noise_location import Location
from probe_design import GROUPS, TEST, metrics, trial
from tools import verify_probe_design as reference


class ProbeDesignTests(unittest.TestCase):
    def test_designs_remove_every_signal_and_span_its_orthogonal_complement(self):
        rng = np.random.default_rng(254)
        signal = rng.normal(size=(7, 1, 8, 16))
        noise = rng.normal(size=(7, 4, 8, 16))
        for method, signs in SIGNS.items():
            basis = contrasts(method)
            s = np.array(signs)
            np.testing.assert_allclose(basis @ s, 0., atol=1.e-14)
            np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1.e-14)
            np.testing.assert_allclose(basis.T @ basis, np.eye(4)-np.outer(s, s)/4., atol=1.e-14)
            raw = estimate(noise, method)
            observed = estimate(signal*s[:, None, None]+noise, method)
            np.testing.assert_allclose(raw, observed, rtol=0., atol=1.e-12)
        for malformed in (noise[:, :3], noise[..., :0], np.array([1., 2.]),
                          np.full_like(noise, np.nan)):
            with self.assertRaises(ValueError):
                estimate(malformed, 'U')
        with self.assertRaises(ValueError):
            contrasts('unknown')
        with self.assertRaises(ValueError):
            covariance('S', 1., -.5, 1., 1.)
        with self.assertRaises(ValueError):
            covariance('U', 1., np.nan, 1., 1.)

    def test_exact_second_moments_and_energy_expectations(self):
        # The nine scaled unit vectors integrate all quadratic forms of the
        # independent sources exactly. No sampling error or tolerances on means.
        raw = np.eye(9)*3.
        conditions = [*GROUPS.values(), *np.eye(4), (.9, .2, .7, 1.4)]
        for w, c, h, r in conditions:
            x, y, z, u, v, a, b, d, e = np.sqrt([w, w, c, h, h, r, r, r, r])[:, None]*raw
            state = np.array([x, x, y, y])
            offset = np.array([z+u+a, z+u+b, z+v+d, z+v+e])
            truth = {'S': (w+h, r), 'B': (w-h, c+2.*h+r), 'U': (w, c+h+r)}
            for method, signs in SIGNS.items():
                observations = np.asarray(signs)[:, None]*state+offset
                probe = contrasts(method) @ observations
                np.testing.assert_allclose(probe @ probe.T/9., covariance(method, w, c, h, r),
                                           rtol=0., atol=1.e-13)
                estimates = estimate(observations.T[..., None, None], method)
                np.testing.assert_allclose(np.mean(estimates, axis=1), truth[method],
                                           rtol=0., atol=1.e-13)
                self.assertTrue((estimates.physical().write >= 0.).all())
                np.testing.assert_array_equal(estimates.physical().read, estimates.read)
            unbalanced = np.array([[r, 0., 0.], [0., 2.*(h+c)+r, np.sqrt(2.)*c],
                                   [0., np.sqrt(2.)*c, 2.*w+h+c+r]])
            np.testing.assert_allclose(covariance('U', w, c, h, r), unbalanced, atol=1.e-13)

    def test_balanced_pair_and_bound(self):
        left, right = worlds()
        np.testing.assert_allclose(covariance('B', *left), covariance('B', *right), atol=1.e-14)
        np.testing.assert_allclose(covariance('B', *left), np.diag([1.2, .8, 1.]), atol=1.e-14)
        self.assertFalse(np.allclose(covariance('U', *left), covariance('U', *right)))
        records = attainable()
        self.assertTrue(np.all(records[:, -1] > 0.))
        self.assertNotEqual(records[0, 1], records[1, 1])
        problem = Location.create(example())
        rng = np.random.default_rng(541)
        controls = problem.choose_write(rng.random(1000), rng.random(1000))
        average = (problem.value(controls, .1)+problem.value(controls, .45))/2.
        np.testing.assert_allclose(average, problem.value(controls, .275), rtol=0., atol=1.e-12)
        self.assertGreaterEqual(average.min(), problem.value(problem.optima(.275), .275)-1.e-12)

    def test_calibrated_policies_with_varying_total_and_projection(self):
        problem = Location.create(example())
        write = np.array([.2, 0., .1, .9])
        read = np.array([.3, 1., .99, 0.])
        policies = problem.calibrated(write, read)
        expected = [Location.create(example(), u+v).optima(u) for u, v in zip(write, read, strict=True)]
        np.testing.assert_allclose(policies, np.array(expected).T, rtol=0., atol=1.e-11)
        for bad in ((-.05, 1.), (0., 0.), (.5, -.1), (1., np.inf), (np.nan, 1.)):
            with self.assertRaises(ValueError):
                problem.calibrated(*bad)

    def test_full_history_and_explicit_contrasts(self):
        self.assertEqual(TEST, reference.SEEDS)
        seeds = range(1535, 1539)
        panel, estimates = trial(seeds)
        # Three measurement designs change the calibration, not the true controls.
        for k in (2, 3):
            np.testing.assert_allclose(panel[:, :, :, 1, :3], panel[:, :, :, k, :3],
                                       rtol=0., atol=1.e-12)
        other = reference.trial(seeds)
        for a, b in zip((panel, estimates), other, strict=True):
            np.testing.assert_allclose(a, b, rtol=0., atol=1.e-9)
        for a, b, n in zip(metrics(panel, estimates), reference.summaries(*other),
                           (136, 636), strict=True):
            self.assertEqual(len(a), n)
            self.assertEqual(list(a), list(b))
            np.testing.assert_allclose(np.stack(list(a.values())), np.stack(list(b.values())),
                                       rtol=0., atol=1.e-9)
        with self.assertRaises(ValueError):
            metrics(panel[:, :2], estimates)
        with self.assertRaises(ValueError):
            metrics(panel, estimates[1:])
