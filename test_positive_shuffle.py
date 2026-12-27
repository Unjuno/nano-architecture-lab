import unittest
from itertools import permutations

import numpy as np

import positive_shuffle as model
import skip_shuffle


class PositiveShuffleTest(unittest.TestCase):
    def test_enumerate_with_repeated_widths(self):
        t = np.array([.5, 0., .5, 1., 0.])
        a = np.array([2., 7., 0., 1., 3.])
        b = np.arange(5.)**2
        def loss(x):
            return np.mean(a*x+b*np.square(x))
        gap, skip, positive, shuffle, support, distinct, count = model.compare(t, a, b)
        fixed = [loss([x, 0., y, z, 0.]) for x, y, z in permutations(t[t > 0])]
        self.assertAlmostEqual(positive, np.mean(fixed))
        self.assertAlmostEqual(shuffle, np.mean([loss(x) for x in permutations(t)]))
        self.assertAlmostEqual(gap+support, loss(t)-shuffle)
        self.assertEqual((distinct, count), (1, 3))

    def test_no_possible_change(self):
        for t in ([0., 0., 0.], [0., .5, 0.], [.5, 0., .5]):
            r = model.compare(np.array(t), np.arange(3.), np.ones(3))
            self.assertEqual((r[0], r[5]), (0., 0))
            self.assertEqual(r[1], r[2])

    def test_consistency(self):
        values = np.array([[1., 2., 3., 4.], [0.]*4, [-3., -2., 1., 2.], [0.]*4])
        args = values, 2., np.arange(4.), np.arange(4.)**2
        result = model.policies(*args)
        prior = skip_shuffle.policies(*args)
        np.testing.assert_allclose([result[1], result[3]], prior[1:3])
        self.assertEqual(result[5:], (1, 2))

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(skip_shuffle.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
