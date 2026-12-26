import unittest

import numpy as np

import phase_levels as phase
import recent_levels as recent


class RecentTest(unittest.TestCase):
    scales = [.96, .76, .93, 1.46]

    def test_common_baselines(self):
        args = 43800, .95, self.scales, 3
        x = recent.sample(*args)
        y = phase.observations(*args)
        np.testing.assert_allclose(x[..., :3], y[..., :3])
        np.testing.assert_array_equal(x[:-1, 0, 0, 5], [-1, 1]*6)
        np.testing.assert_array_equal(x[-1, ..., 5], 0)
        for name in ('fixed', 'shared'):
            expected = phase.fit(y, phase.boundaries(y)[name], self.scales)
            actual = recent.fit(x, self.scales, split=name == 'fixed')
            np.testing.assert_allclose(actual, expected[:len(actual)])

    def test_tie_and_reversed_vote(self):
        x = np.zeros((3, 28, 6))
        x[..., 4] = np.arange(-1, 2)[:, None]
        x[..., 5] = 1
        tables = {name: np.full((2, 4), i) for i, name in
                  enumerate(('negative', 'fixed', 'positive', 'shared', 'pool_neg', 'pool_pos'))}
        g = recent.gains(x, tables)
        np.testing.assert_array_equal(g['vote'][:, 0], [0, 1, 2])
        np.testing.assert_array_equal(g['reverse'], g['vote'][::-1])
        np.testing.assert_array_equal(g['known'], 2)
        np.testing.assert_array_equal(g['pooled_vote'][:, 0], [4, 3, 5])
        np.testing.assert_array_equal(g['early'][:, 24:], 1)
        np.testing.assert_array_equal(g['late'][:, :24], 1)
        x[..., 5] = -1
        np.testing.assert_array_equal(recent.gains(x, tables)['vote'], g['vote'])

    def test_additive_loss(self):
        x = recent.sample(43801, .93, self.scales, 2)
        rng = np.random.default_rng(43802)
        tables = {k: rng.uniform(.76, 1.46, (2, 4))
                  for k in ('negative', 'fixed', 'positive', 'shared', 'pool_neg', 'pool_pos')}
        y = recent.scores(x, tables)
        np.testing.assert_allclose(y['vote'][..., 2], y['early'][..., 2]+y['late'][..., 2],
                                   atol=1e-14)
