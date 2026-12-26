import unittest

import numpy as np

from duration_boundary import fixed
from route_duration import DURATIONS, ONSETS, labels, trial
from route_window import (AGES, KEEP, LENGTH, RHOS, WIDTH, decisions, path_gate, sums,
                          trajectories, trial as previous)


class DurationTest(unittest.TestCase):
    def test_exact_pulse_and_shared_prefix(self):
        ages = np.array([96, 120, 210, 720])
        x = trajectories(52600, .98, .93, 2, ages, durations=DURATIONS)
        for duration, keys in zip(DURATIONS, x, strict=True):
            dots = (keys[..., 1:, :]*keys[..., :-1, :]).sum(-1)
            np.testing.assert_array_equal((dots < .955).sum(-1), duration)
            for i, age in enumerate(ages):
                end = LENGTH-age+duration
                np.testing.assert_allclose(keys[i, :, :end], x[-1, i, :, :end], atol=1e-14)

    def test_previous_controls(self):
        y = trial(52601, .93, .98, batch=1)
        ref = previous(52601, .93, .98, batch=1)[1]
        rows = dict(zip(labels(), y, strict=True))
        for age, step, pulse in zip(AGES, *ref, strict=True):
            np.testing.assert_allclose(rows['step', age, ''], step[[0, 1, 2, 4]])
            if age >= WIDTH:
                np.testing.assert_allclose(rows[WIDTH, age, age-WIDTH], pulse[[0, 1, 2, 4]])
        self.assertEqual(len(y), len(ONSETS)+sum((ONSETS >= d).sum() for d in DURATIONS))

    def test_fixed_against_full_chain(self):
        for before, after in (RHOS, RHOS[::-1]):
            for duration in (1, 24, 32, 33, 64, 65, 96):
                ages = np.arange(duration, 721)
                hit, share = fixed(before, after, duration, ages)
                start = LENGTH-ages[:, None]
                i = np.arange(1, LENGTH)[None]
                rho = np.where((i >= start) & (i < start+duration), after, before)
                gate = path_gate(rho**2, 10)[:, :LENGTH-1-KEEP]
                flags, ratios = decisions(sums(gate[None]**2)[0], 14)
                np.testing.assert_array_equal(hit, flags == (after == .98))
                np.testing.assert_allclose(share, ratios, atol=1e-14)
                self.assertFalse(hit[ages <= KEEP].any())

    def test_incomplete_pulse_rejected(self):
        with self.assertRaises(ValueError):
            fixed(.93, .98, 24, np.array([23]))

    def test_decay_only_reconstructs_suffix(self):
        ages = np.arange(96, 721)
        _, share = fixed(.98, .93, 96, ages, decay_only=True)
        i = np.arange(1, LENGTH)
        start = LENGTH-ages[:, None]
        rho = np.where((i >= start) & (i < start+96), .93, .98)
        decay = 1-(1-rho**2)/9
        suffix = np.cumprod(decay[:, ::-1], axis=1)[:, ::-1]
        gate = suffix[:, 1:LENGTH-KEEP]
        _, ratios = decisions(sums(gate[None]**2)[0], 14)
        np.testing.assert_allclose(share, ratios, atol=1e-14)
