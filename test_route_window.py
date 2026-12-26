import unittest

import numpy as np

from route_shift import CUTS, paths, route, trial as previous
from route_window import (AGES, LENGTH, RHOS, WIDTH, WINDOWS, decisions, profile,
                          trajectories, trial)


class WindowTest(unittest.TestCase):
    def test_aligned_pairs_and_duration(self):
        ages = np.array([0, 24, 102, 216, 720])
        step, pulse = trajectories(52300, .98, .93, 2, ages)
        ref = paths(52300, .98, .93, LENGTH-ages, 2)
        np.testing.assert_allclose(step.reshape(ref.shape), ref, atol=1e-14)
        for age, x, y in zip(ages, step, pulse, strict=True):
            idx = np.arange(1, LENGTH)-(LENGTH-age)
            expected = np.where((idx >= 0) & (idx < WIDTH), .93, .98)
            observed = (y[:, 1:]*y[:, :-1]).sum(-1)
            np.testing.assert_allclose(observed, np.tile(expected, (2, 1)), atol=1e-13, rtol=0)
            end = LENGTH-age+WIDTH
            np.testing.assert_allclose(x[:, :end], y[:, :end], atol=1e-14)

    def test_normalization_and_truncation(self):
        energy = np.random.default_rng(52301).lognormal(0, 5, (32, 28))
        np.testing.assert_array_equal(decisions(energy, 28)[0], route(energy))
        for w in WINDOWS:
            x = energy*2
            x[:, :-w] = 1e10
            for a, b in zip(decisions(x, w), decisions(energy, w), strict=True):
                np.testing.assert_allclose(a, b)
            for rho in RHOS:
                self.assertEqual(decisions(profile(rho)**2, w)[0], rho == .98)
        for w in (0, 3, 30):
            with self.assertRaises(ValueError):
                decisions(energy, w)

    def test_reproduces_previous_at_shared_cuts(self):
        y = trial(52302, .98, .93, batch=2)
        ref = previous(52302, .98, .93, batch=2)[0]
        for i, age in enumerate(AGES):
            if LENGTH-age in CUTS:
                j = list(CUTS).index(LENGTH-age)
                np.testing.assert_allclose(y[0, 0, i, [0, 2, 3, 4]], ref[j, [3, 4, 1, 0]])
        np.testing.assert_allclose(y[..., 1], y[..., 0]-y[:1, ..., 0])
        np.testing.assert_array_equal(y[:, :, 0, 2], 0.)
        np.testing.assert_array_equal(y[:, 0, :2], y[:, 1, :2])
