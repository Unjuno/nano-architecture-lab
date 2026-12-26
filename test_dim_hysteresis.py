import unittest

import numpy as np

from dim_hysteresis import RULES, advance, step, trial
from freeze_gate import trial as reference
from dim_initial import trial as initial


class DimensionHysteresisTests(unittest.TestCase):
    def test_crossings(self):
        high = None
        for d, expected in [(6.9, False), (7.49, False), (7.5, True), (6.5, True),
                            (6.49, False), (7., False)]:
            high = advance(np.array([d]), high)
            state = dict(zip(RULES, high[:, 0]))
            self.assertEqual(state['symmetric'], expected)
            self.assertEqual(state['live'], d >= 7.)
            self.assertEqual(state['static_low'], d >= 6.5)
            self.assertEqual(state['static_high'], d >= 7.5)

    def test_current_guard_at_nine(self):
        previous = np.ones((len(RULES), 2), bool)
        high, bypass, active, _ = step(np.zeros((2, 2)), np.full((2, 24), .89),
                                      np.array([8.99, 9.]), previous, previous)
        self.assertTrue(high.all())
        self.assertFalse(bypass[:, 0].any())
        self.assertTrue(bypass[:, 1].all())
        np.testing.assert_array_equal(active, bypass)

    def test_matches_fixed_boundaries(self):
        high = None
        for d in np.linspace(4., 10., 41).tolist()+np.linspace(10., 4., 41).tolist():
            high = advance(np.array([d]), high)
            states = dict(zip(RULES, high[:, 0]))
            self.assertLessEqual(states['static_high'], states['symmetric'])
            self.assertLessEqual(states['symmetric'], states['static_low'])

    def test_opposite_starts_coalesce(self):
        rows = initial(6, 36502, .9, .035, .1, 32)
        self.assertTrue(np.all(np.diff(rows[:, :, 0], axis=0) <= 0))
        for name in ('live', 'static_low', 'static_high'):
            np.testing.assert_array_equal(rows[:, list(RULES).index(name)], 0.)
        widths = [list(RULES).index(name) for name in ('narrow', 'symmetric', 'wide')]
        self.assertTrue(np.all(np.diff(rows[:, widths, 0], axis=1) >= 0))

    def test_live_and_accounting(self):
        for dim in (5, 6, 10):
            args = dim, 36500, .9, .035, .1, 8
            rows = trial(*args)
            np.testing.assert_allclose(rows[0, 2:5], reference(*args)[0, :3])
            np.testing.assert_allclose(rows[:, 7], rows[:, 8]+rows[:, 9], atol=1e-15)
            np.testing.assert_allclose(rows[:, 6], rows[:, 2]-rows[0, 2])
            self.assertEqual(rows[list(RULES).index('delay_entry'), 8], 0)
            self.assertEqual(rows[list(RULES).index('delay_exit'), 9], 0)


if __name__ == '__main__':
    unittest.main()
