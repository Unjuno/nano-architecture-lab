import unittest

import numpy as np

from gain_interval import observations
from high_bypass import trial as bypass
from high_corr import FIELDS, decisions, trial
from trend_gain import trial as previous


class HighCorrelationTests(unittest.TestCase):
    def test_factorial_masks(self):
        levels = np.square([[.03, .025, .03, .025, .025, .025],
                            [.02, .02, .015, .015, .015, .015]])
        overlap = np.full((6, 24), .95)
        overlap[4, :-4] = .5
        overlap[5] = .5
        masks, blocked, _, eligible = decisions(levels, overlap)
        np.testing.assert_array_equal(eligible, [1, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(masks, [
            [1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0],
            [1, 0, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0]])
        np.testing.assert_array_equal(blocked.sum(0), [0, 1, 1, 1, 0, 0])

    def test_baseline_and_interaction(self):
        args = (12, 35000, .1, 8, 8)
        curves, fixed, _, _ = previous(*args)
        rows = trial(*args)
        risk = rows[:, 0, :, FIELDS.index('vs_none')]
        np.testing.assert_allclose(risk[:, 0], curves[:, :2, 13].sum(1)+curves[:, 2, 17])
        np.testing.assert_allclose(rows[:, 0, 0, FIELDS.index('fixed')], fixed)
        np.testing.assert_allclose(rows[:, 0, 0, FIELDS.index('interaction')],
                                   risk[:, 3]-risk[:, 2]-risk[:, 1]+risk[:, 0], atol=1e-14)
        direct = bypass(12, 35000, .1, 8, True, 8)
        np.testing.assert_allclose(direct[2:4], risk[1, [0, 3]])

    def test_stationary_and_prefix(self):
        def second(lag):
            return list(observations(10, 35001, 0., 8, lag=lag,
                                     with_overlap=True, rotate_space=False))[6:]
        late, high = second(8), second(24)
        for i, args in enumerate(high):
            np.testing.assert_allclose(args[-1], .95)
            if i < 4:
                for a, b in zip(late[i], args):
                    np.testing.assert_array_equal(a, b)


if __name__ == '__main__':
    unittest.main()
