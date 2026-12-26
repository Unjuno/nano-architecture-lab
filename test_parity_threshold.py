import unittest

import numpy as np

from parity_gate import scores
from parity_threshold import TARGETS, choose, evaluate, qualifies, record


class ThresholdTest(unittest.TestCase):
    def test_four_agrees_with_previous_gate(self):
        rng = np.random.default_rng(45700)
        x = rng.random((3, 24, 8, 28, 3))
        x[..., 0] = rng.integers(0, 4, x[..., 0].shape)
        levels = np.array([.76, .92, 1.15, 1.46])
        ref = scores(x, levels).reshape(3, 12, 2, 8).mean(2)
        y = evaluate(record(x, levels), 4)
        np.testing.assert_allclose(y[..., :4], ref[..., [0, 1, 3, 4]], atol=1e-14)
        np.testing.assert_allclose(y[..., 5:7], ref[..., [7, 6]], atol=1e-14)
        np.testing.assert_array_equal(y[..., 4], 0.)

    def test_both_conditions_must_retain_benefit(self):
        data = np.zeros((2, 24, 8, 3))
        data[..., 0] = 8
        data[..., 1] = 1.
        # Losing one of 16 records preserves detection, but loses too much benefit.
        data[:, 2*TARGETS[1], 0, :2] = [6, 4.]
        self.assertTrue(qualifies(evaluate(data, 6)))
        self.assertFalse(qualifies(evaluate(data, 7)))
        self.assertEqual(choose(data), 6)

    def test_no_positive_baseline_benefit(self):
        data = np.zeros((2, 24, 8, 3))
        data[..., 0] = 10
        with self.assertRaises(ValueError):
            choose(data)

    def test_selected_threshold_is_inclusive(self):
        data = np.zeros((2, 24, 8, 3))
        data[..., 0] = 7
        data[..., 1] = 1.
        self.assertEqual(choose(data), 7)
        np.testing.assert_array_equal(evaluate(data, 7)[..., 0], 1.)
        np.testing.assert_array_equal(evaluate(data, 8)[..., 0], 0.)

    def test_removed_and_kept_recover_old_delta(self):
        import csv
        import io
        from parity_threshold import CASES, attribution

        rng = np.random.default_rng(45701)
        x = rng.normal(size=(5, 24, 8, 3))
        x[..., 0] = rng.integers(0, 9, x[..., 0].shape)
        out = io.StringIO()
        attribution(out, x, x, 5)
        rows = [row for row in csv.DictReader(io.StringIO(out.getvalue()))
                if row['rho'] == '0.98' and row['before'] == 'all']
        expected = evaluate(x, 4)[:, :len(CASES), 3].mean()
        self.assertAlmostEqual(sum(float(r['contribution']) for r in rows), expected)
