import unittest
from itertools import permutations

import numpy as np

import skip_assignment
import skip_shuffle as model


class SkipShuffleTest(unittest.TestCase):
    def test_expected_permutation_including_zeros(self):
        values = np.array([[1., 2., 3., 4.], [0.]*4, [-3., -2., 1., 2.], [0.]*4])
        a, b = np.arange(4.), np.arange(4.)**2
        gap, skip, shuffle, active, rows, width, first, second = model.policies(values, 2., a, b)
        self.assertAlmostEqual(skip, skip_assignment.policies(values, 2., a, b)[1])
        losses = [np.mean(a*t+b*np.square(t)) for t in permutations([1., 2/3, 0., 0.])]
        self.assertAlmostEqual(shuffle, np.mean(losses))
        self.assertAlmostEqual(gap, first+second)
        self.assertEqual((active, rows), (1, 2))
        self.assertAlmostEqual(width, 5/3)

    def test_all_skipped_included(self):
        values = np.array([[1., 2.], [0., 0.], [0., 1.], [0., 0.]])
        result = model.policies(values, 1., np.arange(2.), np.ones(2))
        np.testing.assert_array_equal(result, np.zeros(len(model.METRICS)))

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(skip_assignment.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
