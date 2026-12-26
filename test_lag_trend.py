import itertools
import unittest

import numpy as np

import lag_assignment
import lag_gain
import lag_trend as trend
from lag_quota import advantage


class TrendTest(unittest.TestCase):
    def test_level_matches_previous_experiments(self):
        args = (5, 10, .91, .1, 38600)
        rule = (6.5, 1.11, 1.13)
        y = trend.trial(*args, batch=7)[0, 0]
        prior = lag_gain.trial(*args, batch=7)[lag_gain.RULES.index(rule)]
        assignment = lag_assignment.trial(*args, rule, batch=7)
        np.testing.assert_allclose(y[:4], prior[:4], atol=1e-15)
        np.testing.assert_allclose(y[[4, 7]], assignment[2:], atol=1e-15)
        self.assertGreater(y[7], 0)

    def test_windows_and_permutation(self):
        rng = np.random.default_rng(13)
        x = rng.uniform(.01, .3, (9, 22))
        active = np.zeros((5, 9), bool)
        active[2] = True
        active[0, 0] = True
        _, allowed, high = trend.decisions(x, active)
        self.assertFalse(allowed[0])
        self.assertGreater(allowed.sum(), 1)
        for i, start in enumerate((6, 0), 1):
            np.testing.assert_array_equal(high[i], x[:, 12:].sum(1) < x[:, start:start+10].sum(1))
        partial = rng.normal(size=(4, 9))
        scores = trend.score(x, active, partial[2], partial)
        for j, (lo, hi) in enumerate(trend.BANDS):
            for k, select in enumerate(high):
                ref = lag_assignment.contrast(~select, allowed, partial[lo], partial[hi])
                np.testing.assert_allclose(scores[j, k, [1, 4, 7]], np.array(ref)[[0, 2, 3]],
                                           atol=1e-15)
        np.testing.assert_allclose(scores[:, 1, 4], -scores[:, 4, 4], atol=1e-15)

    def test_half_quota_ties_and_oracle(self):
        for n in range(6):
            delta = np.array([3., -2., 1., 7., -4.])[:n]
            scores = np.stack([np.ones(n), -delta, delta])
            choices = [np.mean([delta[list(p)].sum() for p in itertools.combinations(range(n), k)])
                       for k in (n//2, (n+1)//2)]
            best = [min(delta[list(p)].sum() for p in itertools.combinations(range(n), k))
                    for k in (n//2, (n+1)//2)]
            diff = np.mean(best)-np.mean(choices)
            np.testing.assert_allclose(advantage(scores, delta), [0, diff, -diff], atol=1e-15)
        # One certain winner, two tied for the remaining slot.
        y = advantage(np.array([[3, 2, 2, 1]]), np.array([1, 2, 9, 5]))
        self.assertAlmostEqual(y[0], -2.)
