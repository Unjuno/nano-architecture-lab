import unittest

import numpy as np

from marked_gate import MARK, LAGS, sample, schedules
import trace_compare
import trace_gates as model
from trace_read import WriteDirection


class TraceGatesTest(unittest.TestCase):
    def test_only_post_mark_update_and_exact_replication(self):
        _, _, alpha, beta = schedules()
        for _, a, b in model.CASES:
            new_a, new_b = model.gate_schedule(a, b)
            for current, original, value in ((new_a, alpha, a), (new_b, beta, b)):
                np.testing.assert_array_equal(current[:MARK+1], original[:MARK+1])
                np.testing.assert_array_equal(current[MARK+1:], value)
        seeds = [2, 1, 71]
        data = model.trial(seeds)
        np.testing.assert_array_equal(data[:, 0], trace_compare.trial(seeds))
        self.assertEqual(len(model.TEST), 8192)
        self.assertGreater(min(model.TEST), max(trace_compare.TEST))

    def test_coefficient_scale_changes_but_direction_does_not(self):
        key, value, _, _ = schedules()
        keys, _, _ = sample(range(8), key, value)
        for beta in (.5, 1.):
            original, reduced = WriteDirection(), WriteDirection()
            for lag in range(max(LAGS)+1):
                k = keys[:, MARK+lag]
                for tracker, alpha in ((original, .995), (reduced, .98)):
                    tracker.push(k, alpha=alpha, beta=beta if lag else 1., mark=lag == 0)
                np.testing.assert_allclose(reduced.direction, original.direction*(.98/.995)**lag,
                                           rtol=0, atol=2e-15)

    def test_factor_contrasts_average_over_the_other_gate(self):
        data = np.zeros((3, 4, 4, len(model.FIELDS)))
        data[:, :, :, 0] = np.array([4., 2., 7., 3.])[:, None]
        primary, descriptive = model.metrics(data)
        self.assertEqual((len(primary), len(descriptive)), (18, 200))
        np.testing.assert_array_equal(primary['decay_effect'], [-3., -3., -3.])
        np.testing.assert_array_equal(primary['writing_effect'], [2., 2., 2.])
        np.testing.assert_array_equal(descriptive['both lag=32', 'key'], [3., 3., 3.])
        with self.assertRaises(ValueError):
            model.metrics(data[:, :2])
