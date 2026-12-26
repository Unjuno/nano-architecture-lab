import unittest
from itertools import permutations

import numpy as np

from parity_gate import contrast
from parity_threshold import evaluate as threshold
from parity_votes import counts, evaluate, flags, FIELDS


class VoteTest(unittest.TestCase):
    def test_magnitude_and_direction(self):
        code = np.array([[3, 0, 2, 0, 0, 0, 0, 0, 0, 0],
                         [1, 0, 2, 1, 3, 2, 1, 0, 2, 1],
                         [3, 0, 3, 0, 1, 0, 0, 1, 0, 1]], dtype=np.uint8)
        votes, active, jumps = counts(code).T
        np.testing.assert_array_equal(votes, [2, 5, 1])
        np.testing.assert_array_equal(jumps, [2, 0, 2])
        np.testing.assert_array_equal(counts(code), counts(3-code))
        y = flags(contrast(code), votes, active)
        np.testing.assert_array_equal(y['raw5'], [1, 1, 1])
        np.testing.assert_array_equal(y['support5'], [0, 1, 1])
        np.testing.assert_array_equal(y['vote5'], [0, 1, 0])

    def test_votes_can_add_records(self):
        # Six positive unit differences and one negative jump shrink the raw score.
        code = np.array([1, 0]*6+[0, 3])
        votes, active, _ = counts(code)
        y = flags(contrast(code), votes, active)
        self.assertTrue(y['vote5'])
        self.assertFalse(y['raw5'])

    def test_matches_baseline_and_decomposition(self):
        rng = np.random.default_rng(46100)
        c = rng.integers(4, size=(3, 24, 8, 28))
        x = np.concatenate([contrast(c)[..., None], rng.normal(size=(*c.shape[:-1], 2)),
                            counts(c)], axis=-1)
        y = evaluate(x)
        ref = threshold(x[..., :3], 5)
        np.testing.assert_allclose(y['raw5'][:, :-1, 1], ref[..., 3])
        for z in y.values():
            np.testing.assert_allclose(z[..., 2], z[..., 8]-z[..., 7], atol=1e-14)
        np.testing.assert_allclose(y['raw5'][..., 3], 0.)

    def test_matched_permutation(self):
        x = np.zeros((1, 2, 4, 6))
        x[..., 0] = [6, 5, 4, 3]
        x[..., 3] = [5, 3, 5, 1]
        x[..., 2] = [3, 7, 11, 17]
        actual = evaluate(x)['vote5'][0, 0, FIELDS.index('vs_matched')]
        draws = [np.mean([a, 0, b, 0]) for a, _ in permutations([3, 7])
                 for b, _ in permutations([11, 17])]
        self.assertAlmostEqual(actual, draws[0]-np.mean(draws))

    def test_joint_keeps_four_votes_only_with_raw_support(self):
        h = np.array([4, 5, 5, 7])
        votes = np.array([4, 4, 3, 5])
        y = flags(h, votes, np.full(4, 7))
        np.testing.assert_array_equal(y['joint'], [0, 1, 0, 1])
