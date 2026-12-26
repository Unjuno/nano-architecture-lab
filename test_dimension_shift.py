import unittest

import numpy as np

from dimension_shift import BEFORE, SHIFTS, shift_keys, step, summarize, trial
from dim_hysteresis import step as prior_step
from shift_targets import trial as targets
from shift_union import combine, trial as union


class DimensionShiftTests(unittest.TestCase):
    def test_nested_geometry(self):
        for old, new in SHIFTS:
            k = shift_keys(old, new, 37000, .91, 8)
            np.testing.assert_allclose(np.linalg.norm(k, axis=-1), 1.)
            np.testing.assert_array_equal(k[:, 1:, 0], 0.)
            np.testing.assert_allclose((k[:, 1:-1]*k[:, 2:]).sum(-1), .91)
            np.testing.assert_array_equal(np.linalg.matrix_rank(k[:, 1:BEFORE+1]), old)
            np.testing.assert_array_equal(np.linalg.matrix_rank(k[:, BEFORE+1:]), new)
            np.testing.assert_array_equal(np.linalg.matrix_rank(k[:, 1:]), max(old, new))

    def test_direction_is_hidden_from_estimates(self):
        history = None
        bypass = np.zeros((5, 2), bool)
        old_history = None
        old_bypass = np.zeros((8, 2), bool)
        for d in (6., 7.2, 7.6, 6.6, 6.3, 9.):
            levels = np.zeros((2, 2))
            overlap = np.full((2, 24), .92)
            pooled = np.array([d, 10.])
            args = levels, overlap, pooled, pooled[::-1]
            a = step(*args, 5, history, bypass)
            b = step(*args, 10, history, bypass)
            prev = prior_step(levels, overlap, pooled, old_history, old_bypass)
            for x, y, z in zip(a[:3], b[:3], prev[:3]):
                np.testing.assert_array_equal(x[:-1], y[:-1])
                np.testing.assert_array_equal(x[:2], z[[0, 2]])
            self.assertTrue(np.all(a[0][-1] != b[0][-1]))
            history, bypass = a[:2]
            old_history, old_bypass = prev[:2]

    def test_delay_censoring_and_relapse(self):
        wrong = np.array([[[True, True]], [[False, True]], [[True, True]]])
        zero = np.zeros_like(wrong)
        row = summarize(wrong, zero, zero, zero.astype(float))[0]
        np.testing.assert_allclose(row[:4], [2.5, 2., .5, 1.])

    def test_union_ignores_true_dimension(self):
        active = np.array([[0, 1, 0, 1], [0]*4, [0, 0, 1, 1], [0]*4, [1]*4], bool)
        np.testing.assert_array_equal(combine(active)[2], [0, 1, 1, 1])
        active[-1] = False
        np.testing.assert_array_equal(combine(active)[2], [0, 1, 1, 1])
        args = (5, 5, .91, .1, 37002, 8)
        np.testing.assert_allclose(union(*args)[:2, 1], trial(*args)[[0, 2], 6])

    def test_recall_decomposition(self):
        args = (10, 5, .93, .1, 37001, 8)
        ref = trial(*args)
        result = targets(*args)
        np.testing.assert_allclose(result[:, 0], ref[:, 7], atol=1e-15)
        np.testing.assert_allclose(result[:, 0], result[:, 3:].sum(1), atol=1e-15)
        np.testing.assert_array_equal(ref[-1, :4], 0.)


if __name__ == '__main__':
    unittest.main()
