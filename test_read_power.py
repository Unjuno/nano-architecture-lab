import unittest

import numpy as np

import lag_quota
import power_ablation
import power_threshold
import read_power
from dimension_shift import shift_keys, trace_keys
from switch_power import powers


class PowerTest(unittest.TestCase):
    def test_power_independent_of_targets(self):
        keys = shift_keys(5, 10, 39000, .91, 7)
        trace = trace_keys(keys, 5, 10, 12, extra_gains=(1.19,), with_power=True)
        tracker = powers(keys, range(25, 49), sigma=0.)
        for row, (n, power) in zip(trace, tracker, strict=True):
            self.assertEqual(power.shape, (7, n))
            np.testing.assert_allclose(row[-2], power, atol=1e-13)
            np.testing.assert_allclose(row[-1][:, -1], 1.)

    def test_projection_prefix(self):
        keys = shift_keys(6, 8, 39000, .93, 3)
        changed = keys.copy()
        changed[:, 26:] *= -1
        a, b = (next(read_power.sketches(k, 39001)) for k in (keys, changed))
        np.testing.assert_array_equal(a, b)
        signs = np.random.default_rng([39001, 38]).choice([-1., 1.], (3, 49, 64))
        state = np.zeros((3, 16, 64))
        for i in range(1, 26):
            k = keys[:, i:i+1]
            state += k.transpose(0, 2, 1) @ (signs[:, i:i+1]-k @ state)
        r = keys[:, 1:25] @ state
        for y, d in zip(a, (16, 64)):
            np.testing.assert_allclose(y, (r[:, :, :d]**2).mean((1, 2)))

    def test_oracle_and_factorial(self):
        args = (5, 10, .91, .1, 39000, 7)
        x = read_power.trial(*args)
        self.assertAlmostEqual(x[-1], lag_quota.trial(*args)[-1])
        self.assertTrue(np.all(x >= x[-1]-1e-15))
        y = power_ablation.trial(*args)
        z = power_threshold.trial(*args)[-1]
        np.testing.assert_allclose(y[-1, :4], z[:4], atol=1e-15)
        self.assertAlmostEqual(y[-1, -1], z[-1])
        self.assertGreater(y[-1, -1], 0)
        self.assertTrue(np.all(y[:, -1] >= y[-1, -1]))

    def test_threshold_and_last_write(self):
        active = np.zeros((5, 4), bool)
        active[2] = True
        active[0, 3] = True
        samples = np.full((4, 22), .1)
        samples[:, :6] = .4
        power = np.array([[.77, 1], [.78, 0], [.79, 0], [.5, 0]])
        effects = np.array([[2., 4., 8., 16.]])
        result = power_ablation.score(samples, active, np.ones(4), effects, power)
        np.testing.assert_allclose(result[:, 1], [3.5, 3.5, .5, .5])
        np.testing.assert_allclose(result[:, 0], [3.75, 3.75, .75, .75])
