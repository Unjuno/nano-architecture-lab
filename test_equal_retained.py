import unittest

import numpy as np

import equal_retained as model
import positive_shuffle


class EqualRetainedTest(unittest.TestCase):
    def test_support_and_total(self):
        widths = np.array([.1, 0., .2, .9, 0.])
        result = model.equalize(widths)
        np.testing.assert_allclose(result, [.4, 0., .4, .4, 0.])
        self.assertAlmostEqual(result.sum(), widths.sum())
        self.assertEqual(widths[0], .1)

    def test_unchanged(self):
        for widths in ([0., 0.], [.1, 0.], [.1, .1, 0., .1]):
            np.testing.assert_array_equal(model.equalize(np.array(widths)), widths)

    def test_gap_decomposition(self):
        values = np.array([[1., 2., 3., 4.], [0.]*4, [-3., -2., 1., 2.], [0.]*4])
        a, b = np.arange(4.), np.array([1., 3., 5., 9.])
        args = values, 2., a, b
        gap, equal, skip, positive, delta, first, second, distinct, count = model.policies(*args)
        prior = positive_shuffle.policies(*args)
        np.testing.assert_allclose([skip, positive], prior[1:3])
        t = np.array([5/6, 5/6, 0., 0.])
        self.assertAlmostEqual(equal, np.mean(a*t+b*t**2))
        self.assertAlmostEqual(gap, first+second)
        self.assertAlmostEqual(delta, -np.var([1., 2/3])*b[:2].sum()/4)
        self.assertEqual((distinct, count), (1, 2))

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(positive_shuffle.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
