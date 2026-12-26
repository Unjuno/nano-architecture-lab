import unittest

import numpy as np

from dual_rank import DIMS, masks, select, trial
from rank_shift import FIELDS, trial as previous
from rank_window import WINDOWS, rolling


class DualRankTests(unittest.TestCase):
    def test_conjunction_and_order(self):
        levels = np.square([[.03, .02, .04], [.01, .04, 0], [.04, .02, .01]])
        result = masks(levels, (.01, .03))
        np.testing.assert_array_equal(result, [
            [1, 0, 1],
            [1, 1, 0], [0, 1, 0], [1, 1, 1], [1, 0, 0],
            [1, 0, 0], [0, 0, 0], [1, 0, 1], [1, 0, 0]])

    def test_selection_uses_worst_margin(self):
        rows = [dict(method='both', dim=d, width=w, cut=.02, margin=m)
                for w, margins in [(18, (-3, -3, 1)), (20, (-1, 0, 0))]
                for d, m in zip(DIMS, margins)]
        self.assertEqual(select(rows), (20, .02))
        with self.assertRaises(ValueError):
            select(rows[:-1])

    def test_short_matches_window_and_paired_differences(self):
        for dim in DIMS:
            scores = trial(dim, 33100, WINDOWS[1:], (.01, .03), batch=8)
            old = previous(dim, 33100, 8, detector=rolling, control=False)
            ref = old[15-dim, 'all'][1:]
            np.testing.assert_allclose(scores[0, :, 1, :len(FIELDS)], ref, atol=1e-14)
            self.assertTrue(np.all(scores[1, ..., 0] <= scores[0, ..., 0]))
            np.testing.assert_allclose(scores[1, ..., -2],
                                       scores[1, ..., 1]-scores[0, ..., 1])
            np.testing.assert_allclose(scores[:, :, 0, -1],
                                       scores[:, :, 0, 1]-scores[:, :, 1, 1])


if __name__ == '__main__':
    unittest.main()
