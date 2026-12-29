"""Tests for query orientation, shared-noise placement and terminal control."""
import unittest

import numpy as np

from examples.contrast_floor import pair
from examples.noise_budget import compare
from noise_choice import estimate
from noise_regret import trial as previous
from signed_calibration import TEST, metrics, samples, trial
from signed_probes import contrast, moments, orientations
from tools import verify_signed_calibration as reference


class SignedCalibrationTests(unittest.TestCase):
    def test_signal_and_upstream_cancel_for_every_orientation(self):
        rng = np.random.default_rng(252)
        signal, shared, a, b = rng.normal(size=(4, 4, 5, 9))
        for k in range(6):
            s = orientations(5, k)
            self.assertEqual((s < 0.).sum(), k)
            actual = contrast(signal+shared+a, s[:, None]*(signal+shared+b), s)
            np.testing.assert_allclose(actual, estimate(a, b).matrix, rtol=0., atol=1.e-13)
        np.testing.assert_allclose(contrast(a, b, np.ones(5)), estimate(a, b).matrix)
        for bad in (np.zeros(5), [1.]*4, np.nan, np.zeros((5, 1))):
            with self.assertRaises(ValueError):
                contrast(a, b, bad)
        for x, y in ((a, b[:, :3]), (a, np.full_like(a, np.inf)), (a[:, :, :0], b[:, :, :0])):
            with self.assertRaises(ValueError):
                contrast(x, y, np.ones(5))
        for args in ((0, 5, 0, 0., 0.), (2, 1, 3, 0., 0.), (2, 1, -1, 0., 0.),
                     (2, 1, .5, 0., 0.), (1, 1, 1, .2, .9), (1, 0, 0, .1, .1),
                     (2, 1, 1, .2, np.nan), (2, 1, 1, -.2, .2)):
            with self.assertRaises(ValueError):
                moments(*args)

    def test_exact_placement_and_variance(self):
        # Cycle over a complete orthogonal set of source errors. The resulting
        # probe energies integrate quadratics exactly in all 3 active sources.
        for k in range(5):
            s = orientations(4, k)
            for f, h in ((0., 0.), (.75, 0.), (.375, .375), (0., .75), (0., 1.)):
                a, b, z = np.sqrt(3.)*np.eye(3)[:, :, None, None]/np.sqrt(5.)
                scale = np.sqrt(1.-f-h)
                left = np.broadcast_to(scale*a+np.sqrt(h)*z, (3, 4, 5))
                right = np.broadcast_to(s[:, None]*scale*b+np.sqrt(h)*z, left.shape)
                truth, variance = moments(4, 5, k, f, h)
                self.assertAlmostEqual(contrast(left, right, s).mean(), truth)
                self.assertAlmostEqual(truth, 1.-f-h*(1.-k/2.))
                self.assertAlmostEqual(variance, ((4-k)*(1.-f-h)**2+k*(1.-f+h)**2)/40.)
        self.assertEqual(moments(16, 16, 8, 0., .75), (1., 1.5625/128.))
        self.assertEqual(moments(16, 16, 8, .75, 0.)[0], .25)
        self.assertEqual(moments(16, 16, 8, .375, .375)[0], .625)

    def test_identical_contrast_does_not_identify_the_gate(self):
        for seed in (17, 104, 252):
            values = pair(seed)
            np.testing.assert_allclose(values, np.full_like(values, values[0, 0]), atol=1.e-14)
        ratios = samples(range(900, 930))
        np.testing.assert_allclose(ratios[:, 0, 0], ratios[:, 1, 1], rtol=0., atol=1.e-14)
        table = compare(.5, 1.)
        self.assertGreater(table[0, 0], table[-1, 0])
        np.testing.assert_allclose(table[2, 2:], 1./48., rtol=0., atol=1.e-14)
        # A random mixture of gates cannot beat the supporting lower bound.
        y = np.linspace(0., 1., 1001)
        x = np.square(y)
        regret = np.array([1./(1.+16.*x)+s*s*x-s/2.+s*s/16. for s in (.5, 1.)])
        self.assertGreaterEqual(np.min((7*regret[0]+5*regret[1])/12.), 1./48.-1.e-13)

    def test_independent_solver_and_previous_controls(self):
        self.assertEqual(TEST, reference.SEEDS)
        seeds = range(1334, 1338)
        panel, estimates = trial(seeds)
        old, _ = previous(seeds)
        np.testing.assert_allclose(panel[:, :, 1, [0, 1]], old[:, :, 3, [2, 1]], atol=1.e-10)
        np.testing.assert_allclose(panel[:, :, 0, 2, 1:], panel[:, :, 1, 3, 1:], atol=1.e-10)
        check = reference.trial(seeds)
        for x, y in zip((panel, estimates), check, strict=True):
            np.testing.assert_allclose(x, y, atol=1.e-9, rtol=0.)
        for a, b, n in zip(metrics(panel, estimates), reference.summaries(*check),
                           (104, 228), strict=True):
            self.assertEqual(len(a), n)
            self.assertEqual(list(a), list(b))
            np.testing.assert_allclose(np.stack(list(a.values())), np.stack(list(b.values())),
                                       atol=1.e-9, rtol=0.)
        with self.assertRaises(ValueError):
            metrics(panel[:, :2], estimates)
        with self.assertRaises(ValueError):
            metrics(panel, estimates[:-1])
