import unittest

import numpy as np

from corr_guard import score
from corr_range import observations
from hysteresis import LENGTHS, metrics, oscillations, trial, update
from key_switch import streams


class HysteresisTests(unittest.TestCase):
    def test_phase_and_schedule(self):
        k = oscillations(8, 35800, .9, .035, 8, 12)
        dots = (k[:, 1:-1]*k[:, 2:]).sum(-1)
        phase = np.arange(8)[:, None]/8 + np.arange(LENGTHS[-1]-1)/12
        np.testing.assert_allclose(dots, .9+.035*np.sin(2*np.pi*phase))
        with self.assertRaises(ValueError):
            next(streams(8, 35801, 8, schedule=np.zeros((8, 48))))

    def test_latch_path(self):
        state = np.zeros((4, 1), dtype=bool)
        for rho, expected in [(.90, [1, 0, 0, 1]), (.92, [1, 1, 1, 1]),
                              (.89, [0, 1, 0, 1]), (.885, [0, 0, 0, 1]),
                              (.87, [0, 0, 0, 0])]:
            state, active, _ = update(np.zeros((2, 1)), np.full((1, 20), rho),
                                      np.array([10.]), state)
            np.testing.assert_array_equal(state[:, 0], expected)
            np.testing.assert_array_equal(active, state)

    def test_estimated_dimension_guard(self):
        state, _, _ = update(np.zeros((2, 2)), np.full((2, 20), .89),
                             np.array([8.9, 9.]), np.ones((3, 2), bool), guarded=True)
        np.testing.assert_array_equal(state, [[0, 0], [1, 1], [0, 1]])

    def test_instant_matches_previous(self):
        for args in observations(8, 35802, .91, .1, 8):
            g, p, s, levels, overlap, pooled = args
            _, active, gain = update(levels, overlap, pooled, np.zeros((4, 8), bool))
            up = np.minimum(1., g*gain[:, None])
            change = ((up-g)*(p*(up+g)-2*s)).mean(1)
            self.assertAlmostEqual(metrics(active, active, change)[0, 2], score(*args)[3])

    def test_accounting_and_shared_controls(self):
        args = (6, 35803, .9, .035, .1, 8)
        a, b = trial(*args), trial(*args, guarded=True)
        np.testing.assert_allclose(a[[0, 3]], b[:2])
        np.testing.assert_allclose(a[:, 5], a[:, 6]+a[:, 7], atol=1e-15)
        self.assertEqual(a[2, 6], 0.)
        self.assertEqual(a[3, 7], 0.)


if __name__ == '__main__':
    unittest.main()
