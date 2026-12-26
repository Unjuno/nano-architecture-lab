from itertools import combinations
import unittest

import numpy as np

from neighbor_gate import scores, updates
from neighbor_levels import scores as ungated
from neighbor_period import sample


class GateTest(unittest.TestCase):
    levels = np.array([.76, .92, 1.15, 1.46])

    def test_block_one_edge_without_redistributing_weight(self):
        code = np.array([0, 1, 3, 0], dtype=np.uint8)
        y = updates(code, self.levels)
        np.testing.assert_allclose(y['gate'][0], [.04, -.02, 0., 0.])
        np.testing.assert_allclose(y['loose'][0], [.04, -.02+.54/8, -.54/8, 0.])

    def test_random_moments_by_enumeration(self):
        for seq in ([1, 2, 0, 3, 2], [1, 1, 1, 1], [0, 0, 1, 1], [3, 0, 1, 1, 2]):
            code = np.array(seq)
            m = self.levels[code]
            d = abs(np.diff(code))
            draws = []
            for subset in combinations(np.flatnonzero(d), np.count_nonzero(d == 1)):
                change = np.zeros(len(code))
                for i in subset:
                    change[i] += (m[i+1]-m[i])/8
                    change[i+1] -= (m[i+1]-m[i])/8
                change[[0, -1]] *= 2
                draws.append(change)
            result = updates(code, self.levels)
            mean, var = result['random']
            np.testing.assert_allclose(mean, np.mean(draws, axis=0), atol=1e-15)
            np.testing.assert_allclose(var, np.var(draws, axis=0), atol=1e-15)
            np.testing.assert_array_equal(mean, result['scaled'][0])

    def test_matches_ungated_baselines(self):
        x = sample(44400, .98, [1., .76, .93, 1.46], 2)
        y = scores(x, self.levels)
        base = ungated(x, (self.levels, .1, .2))
        for name in ('shared', 'quarter'):
            np.testing.assert_allclose(y[name][:, :2], base[name][:, :2], atol=1e-14)
        self.assertTrue((y['random'][:, 0] >= y['scaled'][:, 0]-1e-14).all())

    def test_half_block_cancellation(self):
        from gate_strength import CASES, schedules
        paths = schedules(2)
        for i, (strength, offset) in enumerate(CASES):
            means = paths[2*i].reshape(2, -1, 24).mean(-1)
            np.testing.assert_allclose(abs(means), 0. if offset else strength, atol=1e-15)
            np.testing.assert_array_equal(paths[2*i], -paths[2*i+1])
