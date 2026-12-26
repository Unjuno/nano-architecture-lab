import unittest

import numpy as np

from freeze_gate import MODES, inputs, split, trial, update
from hysteresis import trial as original
from replay_gate import measure, trial as replay


class FreezeTests(unittest.TestCase):
    def test_frozen_inputs_are_not_overwritten(self):
        overlap = np.full((2, 12), .91)
        frozen = inputs(np.full_like(overlap, .95), np.array([6., 10.]))
        current = inputs(overlap, np.array([8., 6.]))
        prior = np.zeros((len(MODES), 2), bool)
        latch, active, _ = update(np.zeros((2, 2)), overlap, current, frozen, prior)
        np.testing.assert_array_equal(latch, [[1, 0], [1, 1], [0, 1], [1, 1],
                                              [0, 1], [1, 0]])
        np.testing.assert_array_equal(latch, active)
        np.testing.assert_allclose(frozen[0], .95)

    def test_only_stop_guard_changes(self):
        overlap = np.full((1, 12), .89)
        frozen = inputs(overlap, np.array([10.]))
        current = inputs(overlap, np.array([8.]))
        prior = np.ones((len(MODES), 1), bool)
        latch, _, _ = update(np.zeros((2, 1)), overlap, current, frozen, prior)
        np.testing.assert_array_equal(latch[:, 0], [0, 0, 1, 1, 0, 1])

    def test_split_interaction(self):
        self.assertEqual(split([11, 3, 5, 1]), (6, 4))

    def test_local_counterfactuals(self):
        prior = np.zeros(6, bool)
        states = np.array([[1, 1, 1, 1, 0, 0], [0, 1, 0, 1, 1, 0],
                           [1, 0, 0, 1, 0, 1], [0, 0, 0, 0, 0, 0]], bool)
        stats = measure(prior, states, np.ones(6))
        np.testing.assert_allclose(stats*6, [4, 1, 1, 1, 1, 4, 1, 1, -1, -1])

    def test_replay_preserves_live_history(self):
        args = (8, 36102, .90, .015, .1, 8)
        row = replay(*args)
        self.assertAlmostEqual(row[0], trial(*args)[0, 0])
        self.assertAlmostEqual(row[1:5].sum(), row[0])

    def test_accounting_and_live_baseline(self):
        for dim in (6, 10):
            args = (dim, 36100, .90, .035, .1, 8)
            rows = trial(*args)
            np.testing.assert_allclose(rows[0, :3], original(*args, guarded=True)[2, :3])
            np.testing.assert_allclose(rows[:, 3], rows[:, 0]-rows[0, 0])
            np.testing.assert_allclose(rows[:, 4], rows[:, 2]-rows[0, 2])
            self.assertAlmostEqual(rows[3, 3]+rows[0, 6:8].sum(), 0)
            self.assertAlmostEqual(rows[3, 4]+rows[0, 8:10].sum(), 0)


if __name__ == '__main__':
    unittest.main()
