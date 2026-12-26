import unittest

import numpy as np

from exponent_boundary import ratios, segment
from route_exponent import (KEEP, LENGTH, MID, RHOS, RULES, classify, decisions, sums,
                            trial)
from route_window import path_gate


class ExponentTest(unittest.TestCase):
    def test_direct_readout_power(self):
        rng = np.random.default_rng(52900)
        squared = rng.uniform(.90, .99, (8, LENGTH-1))**2
        dim = rng.uniform(8., 12., (8, 1))
        flags, shares = classify(squared, dim)
        gate = path_gate(squared, dim)[:, :LENGTH-1-KEEP]
        for i, (width, exponent) in enumerate(RULES):
            adjusted = gate*(1-squared[:, :gate.shape[1]])**(exponent-1)
            expected, ratio = decisions(sums(adjusted[None]**2)[0], width)
            np.testing.assert_array_equal(flags[i], expected)
            np.testing.assert_allclose(shares[i], ratio, atol=1e-14)

    def test_constant_and_unit_overlap(self):
        for rho in RHOS:
            flags, shares = classify(np.full((1, LENGTH-1), rho**2), 10)
            np.testing.assert_array_equal(flags, rho > MID)
            np.testing.assert_allclose(shares[1:], shares[1, 0])
        _, shares = classify(np.ones((1, LENGTH-1)), 10)
        np.testing.assert_array_equal(shares[:-1], 0.)
        self.assertAlmostEqual(shares[-1, 0], .5)

    def test_piecewise_sums_against_path(self):
        for before, after in (RHOS, RHOS[::-1]):
            for duration in (1, 48, 75, 82, 120):
                ages = np.arange(duration, 721)
                elapsed = np.arange(1, LENGTH)-(LENGTH-ages[:, None])
                rho = np.where((elapsed >= 0) & (elapsed < duration), after, before)
                _, shares = classify(rho**2, 10)
                for i, (width, exponent) in enumerate(RULES):
                    if width == 14:
                        expected = ratios(before, after, exponent, ages, duration)
                        np.testing.assert_allclose(shares[i], expected, atol=1e-13, rtol=1e-12)

    def test_sqrt_segment_identity(self):
        rho = .98
        decay = 1-(1-rho**2)/9
        for n in (0, 1, 24, 168):
            self.assertAlmostEqual(segment(0., n, rho, .5),
                                   9*(1-decay**(2*n))/(1+decay))

    def test_paired_controls(self):
        y = trial(52901, .93, .98, batch=2)
        np.testing.assert_allclose(y[..., 1], y[..., 0]-y[:1, ..., 0])
        np.testing.assert_allclose(y[..., 2], y[..., 0]-y[1:2, ..., 0])
        np.testing.assert_array_equal(y[:, 0, 3], 0.)
