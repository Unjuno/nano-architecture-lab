import unittest

import numpy as np

from lab import unit
from online import DIM, percentile, schedules, select, streams


class OnlineTests(unittest.TestCase):
    def test_percentile_calibration(self):
        rng = np.random.default_rng(426)
        keys = unit(rng.normal(size=(32768, DIM)))
        scores = percentile(keys[:, 0])
        for threshold in (.1, .25, .5, .9):
            self.assertAlmostEqual(np.mean(scores < threshold), threshold,
                                   delta=.01)
        np.testing.assert_allclose(percentile(np.array([-1., 0., 1.])), [1, 0, 1])

    def test_exact_quota_including_extremes(self):
        for scores in (np.zeros(31), np.ones(31), np.linspace(0., 1., 31)):
            for budget in range(1, 33):
                rates = select(scores, budget)
                self.assertEqual(rates.sum(), budget)
                self.assertEqual(rates[0], 1.)
        with self.assertRaises(ValueError):
            select([.5], 3)

    def test_online_prefix_independent_of_future(self):
        _, keys, scores = next(streams(32, 427))
        for cut in (2, 12, 25):
            altered = keys.copy()
            altered[cut:] = keys[0]
            for budget in (8, 16):
                before = dict(schedules(keys, budget, scores))['online']
                after = dict(schedules(altered, budget, scores))['online']
                np.testing.assert_array_equal(before[:cut], after[:cut])

    def test_fixed_threshold_and_forced_tail(self):
        scores = [.1, .45, .7, .99]
        np.testing.assert_array_equal(select(scores, 3), [1, 1, 0, 0, 1])
        np.testing.assert_array_equal(select(scores, 3, fixed=True), [1, 1, 1, 0, 0])
        np.testing.assert_array_equal(select(np.ones(4), 3, fixed=True),
                                      [1, 0, 0, 1, 1])

    def test_identical_key_sets_and_budget(self):
        streams_by_order = list(streams(64, 428))
        reference = streams_by_order[0][1]
        for _, keys, scores in streams_by_order:
            np.testing.assert_array_equal(keys[0], reference[0])
            self.assertEqual(set(map(tuple, keys)), set(map(tuple, reference)))
            for budget in (8, 16):
                for _, rates in schedules(keys, budget, scores):
                    self.assertAlmostEqual(rates.sum(), budget)


if __name__ == '__main__':
    unittest.main()
