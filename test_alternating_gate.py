import itertools
import unittest

import numpy as np

from alternating_gate import contributions, masks, observations, scores
from neighbor_gate import scores as distance_scores


class AlternatingTest(unittest.TestCase):
    levels = np.array([.76, .92, 1.15, 1.46])

    def test_turns_stop_at_plateaus(self):
        x = np.array([0, 1, 0, 0, 1, 2, 1, 2], dtype=np.uint8)
        eligible, turn, triple = masks(x)
        np.testing.assert_array_equal(eligible, [1, 1, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(turn, [0, 0, 0, 1, 0, 0, 0])
        np.testing.assert_array_equal(triple, [1, 1, 0, 1, 0, 0, 0])
        np.testing.assert_array_equal(masks(np.array([0, 3, 2]))[1], [0, 0])

    def test_same_distance_baseline(self):
        x = observations(44800, [1., .76, .93, 1.46], 2)
        y = scores(x, self.levels)
        ref = distance_scores(x, self.levels)['gate']
        np.testing.assert_allclose(y[:, 0], ref[:, 1], atol=1e-14)
        np.testing.assert_allclose(y[:, 6], ref[:, -1])
        x[..., 3] = np.nan
        np.testing.assert_array_equal(y, scores(x, self.levels))

    def test_uniform_subsets_only_use_distance_eligible_edges(self):
        code = np.array([0, 1, 0, 3, 2, 1, 1, 2])
        m = self.levels[code]
        x = np.zeros((1, len(code), 4))
        x[0, :, 0] = code
        x[0, :, 1] = np.arange(1, len(code)+1)
        eligible, turn, _ = masks(code)

        def loss(mask):
            d = sum(contributions(m, mask))
            return (((m+d)**2-m**2)*x[0, :, 1]).sum()

        draws = []
        for idx in itertools.combinations(np.flatnonzero(eligible), int(turn.sum())):
            draws.append(loss(np.isin(np.arange(len(eligible)), idx)))
        y = scores(x, self.levels)
        self.assertAlmostEqual(y[3], loss(turn)-np.mean(draws))
        self.assertAlmostEqual(y[1], loss(turn))

    def test_constant_and_alternating_codes(self):
        x = np.zeros((2, 1, 28, 4))
        x[1, 0, :, 0] = np.arange(28) % 2
        x[..., 1] = 1.
        y = scores(x, self.levels)
        np.testing.assert_array_equal(y[0], 0.)
        np.testing.assert_array_equal(y[1, [1, 3, 4, 7, 8]], 0.)

    def test_parity_is_invariant_to_phase_and_code_inversion(self):
        from parity_gate import detect

        code = np.ones((2, 28), np.uint8)
        code[0, :6:2] = 0
        code[1, :8:2] = 0
        for seq in (code, 3-code, code[:, ::-1]):
            np.testing.assert_array_equal(detect(seq), [False, True])

    def test_parity_matches_distance_or_turn(self):
        from parity_gate import scores as parity

        x = np.zeros((2, 3, 28, 4))
        x[..., 1] = 1.
        x[0, :, :3, 0] = [0, 1, 0]
        x[1, :, :, 0] = np.arange(28) % 2
        y = parity(x, self.levels)
        np.testing.assert_allclose(y[:, 1:3], scores(x, self.levels)[:, :2])
        np.testing.assert_array_equal(y[:, 0], [0., 1.])
        np.testing.assert_array_equal(y[:, 3], [y[0, 1], y[1, 2]])
        np.testing.assert_array_equal(y[:, 6], 0.)
