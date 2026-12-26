import unittest

import numpy as np

from capacity import risk
from online import select
from order_bias import choose, first_error, reorder, sample
from sequence import encode


class OrderBiasTests(unittest.TestCase):
    def setUp(self):
        self.keys, self.scores, self.priority = sample(32, range(6900, 6916))

    def test_selected_positions_only(self):
        for high_first in (True, False):
            for size in (0, 8, 31):
                indices = reorder(self.scores, self.priority, size, high_first)
                for row, priority, scores in zip(indices, self.priority, self.scores):
                    selected = np.sort(priority[:size])
                    untouched = priority[size:]
                    np.testing.assert_array_equal(row[untouched], untouched)
                    np.testing.assert_array_equal(np.sort(row), np.arange(31))
                    expected = np.sort(scores[selected])
                    np.testing.assert_array_equal(scores[row[selected]],
                                                  expected[::-1] if high_first else expected)

    def test_matches_previous_gates(self):
        for fixed in (False, True):
            expected = [select(s, 16, fixed=fixed)[1:] for s in self.scores]
            np.testing.assert_array_equal(choose(self.scores, 16, float(fixed)), expected)

    def test_midpoint_prefix_and_quota(self):
        scores = self.scores.copy()
        before = choose(scores, 8, .5)
        scores[:, 12:] = 0.
        after = choose(scores, 8, .5)
        np.testing.assert_array_equal(before[:, :12], after[:, :12])
        for mask in (before, after):
            np.testing.assert_array_equal(mask.sum(1), 7)

    def test_reverse_equals_forward(self):
        for weight in (0., .5, 1.):
            mask = choose(self.scores, 8, weight)
            accepted = self.keys[:, 1:][mask].reshape(len(mask), 7, -1)
            actual = first_error(self.keys[:, 0], accepted)
            for keys, writes, error in zip(self.keys, mask, actual):
                matrix = encode(keys, np.eye(32)[None], np.r_[1., writes])[0]
                self.assertAlmostEqual(error, risk(keys, matrix, .03)[0], places=12)


if __name__ == '__main__':
    unittest.main()
