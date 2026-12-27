import unittest

import numpy as np

import key_rank as model
import prefix_rank


class KeyRankTest(unittest.TestCase):
    def test_signed_change_and_repeated_rows(self):
        gates = np.array([[1., 2., 3.], [5., 6., 7.]])
        change = np.array([-.9, .1, -.2])
        scores = model.scores((None, (gates, change)), np.array([2, 0, 1, 0]))
        np.testing.assert_array_equal(scores, [[3, 1, 2, 1], [-.2, -.9, .1, -.9]])
        # Gate-derived widths are 1, 2/3, 1/6, 1/6 in descending order.
        for i in range(4):
            row = np.eye(4)[i]
            result = model.policies(scores, 1., row, row)
            widths = [[1/6], [1., 2/3], [1/6], [1., 2/3]][i]
            self.assertAlmostEqual(result[1], np.mean([t+t*t for t in widths])/4)
            self.assertEqual(result[-1], 1)

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(prefix_rank.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
