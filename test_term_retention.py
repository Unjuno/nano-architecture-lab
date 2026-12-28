from importlib.util import find_spec
import unittest

import numpy as np

import first_components
import pooled_compare
import route_timing
import term_retention as trial
from trace_read import propagate


class TermRetentionTest(unittest.TestCase):
    def test_disjoint_seeds_and_known_windows(self):
        self.assertGreater(trial.TEST[0], pooled_compare.TEST[-1])
        self.assertEqual(len(trial.TEST), 32768)
        self.assertEqual(trial.WINDOWS['sparse'], route_timing.LAGS)
        self.assertEqual(trial.WINDOWS['dense'], tuple(range(1, 9)))
        self.assertEqual(trial.WINDOWS['first']+trial.WINDOWS['middle']+trial.WINDOWS['late'],
                         trial.LAGS)

    def test_drop_first_term_only(self):
        mark = np.array([[1., 0., 0.]])
        before = mark+np.array([[0., 0., .5]])
        key = np.array([[.6, .8, 0.]])
        start = (mark, before, before, before, before)
        queries, product, previous = trial.advance(start, np.array([1.]), key, np.array([-.4]),
                                                   first=True, beta=1.)
        f, h, d, k, t = queries
        np.testing.assert_array_equal(t, d)
        np.testing.assert_array_equal(h, k)
        np.testing.assert_array_equal(previous, h)
        np.testing.assert_allclose(t-h, -.4*key)
        np.testing.assert_allclose(h-f, [[0., 0., .4975]])
        second = np.array([[0., 0., 1.]])
        new, signal, omitted = trial.advance(queries, product, second, np.array([-.5]),
                                              first=False, beta=.5)
        np.testing.assert_allclose(signal, [.2])
        np.testing.assert_allclose(new[3]-new[1], .1*second)
        np.testing.assert_allclose(new[4]-omitted, .1*second)
        np.testing.assert_allclose(new[4]-new[3], propagate(-.4*key, second, .995, .5))
        np.testing.assert_allclose(omitted, new[2])

    def test_fallback_disables_product_for_whole_trajectory(self):
        mark = np.array([[1., 0.]])
        repeat = (mark,)*5
        product = np.zeros(1)
        for j in range(4):
            repeat, product, previous = trial.advance(repeat, product, np.array([[.6, .8]]),
                                                     np.array([.8]), first=j == 0, beta=.5)
            for q in repeat:
                np.testing.assert_array_equal(q, previous)
            np.testing.assert_array_equal(product, 0.)

    def test_both_original_schedules_match(self):
        seeds = [386, 74, 37, 900, 12]
        data = trial.trial(seeds)
        first, later = first_components.trial(seeds)
        original = route_timing.trial(seeds)
        np.testing.assert_allclose(data[:, 0, 0][:, [0, 1, 4]], first[:, -1][:, [0, 1, 3]],
                                   rtol=0., atol=1.e-13)
        np.testing.assert_allclose(data[:, :, 1:8, :][..., [0, 4]], later, rtol=0., atol=1.e-13)
        np.testing.assert_allclose(data[:, :, [0, 7, 8, 9]][..., [0, 4, 6]],
                                   original[:, 2:, :, :][..., [0, 2, 3]], rtol=0., atol=1.e-13)
        np.testing.assert_array_equal(data[:, :, :5, 7], data[:, :, :5, 0])
        np.testing.assert_array_equal(data[:, :, 5:, 7], data[:, :, 5:, 4])
        np.testing.assert_array_equal(data[:, :, 0, 8], data[:, :, 0, 1])
        np.testing.assert_array_equal(data[:, :, 1:, 8], data[:, :, 1:, 4])
        np.testing.assert_array_equal(data[:, :, 0, 5], data[:, :, 0, 1])

    @unittest.skipUnless(find_spec('scipy'), 'SciPy needed for full-history verification')
    def test_dense_masking(self):
        from tools import verify_term_retention as dense
        seeds = range(276, 285)
        a, b = trial.trial(seeds), dense.trial(seeds)
        np.testing.assert_allclose(a, b, rtol=0., atol=1.e-13)
        for x, y, n in zip(trial.metrics(a), dense.summaries(b), [56, 252], strict=True):
            self.assertEqual(len(x), n)
            self.assertEqual(list(x), list(y))
            np.testing.assert_allclose(list(x.values()), list(y.values()), rtol=0., atol=1.e-13)
