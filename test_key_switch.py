import unittest

import numpy as np

from age_gate import prefixes
from key_switch import BEFORE, gates, path_gate, streams
from switch_power import calibrate, powers


class SwitchTests(unittest.TestCase):
    def test_change_point_and_shared_prefix(self):
        seen = {}
        for old, new, keys in streams(15, 29200):
            dots = (keys[:, 1:-1]*keys[:, 2:]).sum(-1)
            np.testing.assert_allclose(dots[:, :BEFORE-1], old)
            np.testing.assert_allclose(dots[:, BEFORE-1:], new)
            if old in seen:
                np.testing.assert_array_equal(keys[:, :BEFORE+1], seen[old])
            seen[old] = keys[:, :BEFORE+1]

    def test_constant_controls(self):
        for old, new, keys in streams(5, 29201):
            if old == new:
                for length in (25, 32, 48):
                    outputs = gates(keys[:, 1:length+1])
                    for gate in outputs.values():
                        np.testing.assert_allclose(gate, outputs['history'], atol=1e-14)

    def test_path_prediction_and_boundary(self):
        for old, new, keys in streams(5, 29202, batch=1024):
            n = BEFORE + 4
            _, _, signal = next(prefixes(keys[:, :n+1], [n]))
            squared = np.array([[old**2]*(BEFORE-1) + [new**2]*4])
            expected = path_gate(squared, 5)[0]
            np.testing.assert_allclose(signal[:, 1:].mean(0), expected, atol=.04)
            self.assertAlmostEqual(expected[BEFORE-1], (1-new**2)*(1-(1-new**2)/4)**3)

    def test_recursive_power_matches_direct_read(self):
        lengths = (25, 28, 48)
        for _, _, keys in streams(15, 29203, batch=8):
            tracked = dict(powers(keys, lengths))
            for length, direct, _ in prefixes(keys, lengths):
                np.testing.assert_allclose(tracked[length], direct[:, 1:], atol=1e-14)
                adjusted = calibrate(gates(keys[:, 1:length+1])['path'], tracked[length])
                self.assertTrue(np.all((adjusted >= 0) & (adjusted <= 1)))
                np.testing.assert_array_equal(adjusted[:, -1], 1.)


if __name__ == '__main__':
    unittest.main()
