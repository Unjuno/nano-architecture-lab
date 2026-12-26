import csv
import io
import unittest

import numpy as np

import route_headroom as prior
from route_threshold import (METRICS, TEST, TRAIN, aggregate, boundary, capture, compare,
                             events, optimum, train)


def example():
    rng = np.random.default_rng(85224)
    dest = np.column_stack([np.arange(96)%16, np.arange(96)//16%2,
                            np.arange(96)//32%2, np.arange(96)%4])
    return dest, (rng.normal(size=(4, 2, 96)), rng.normal(size=(2, 96)))


class ThresholdTest(unittest.TestCase):
    def test_ties_and_limits(self):
        x = np.array([0., .2, .2, .7, 1.])
        delta = np.array([-1., -5., 6., -1., 3.])
        self.assertLess(optimum(x, delta), .2)
        self.assertEqual(optimum(x, abs(delta)), -1.)
        self.assertEqual(optimum(x, -abs(delta)), 1.)
        self.assertEqual(optimum([], []), -1.)
        np.testing.assert_array_equal(boundary(np.array([0., 0., 1., -2.]),
                                               np.array([0., -1., 0., 2.])), [0., 0., 1., .5])

    def test_full_scan(self):
        records = [(3, None), (16, example()), (16, example())]
        n, seed, cuts, delta, avg = events(records)
        self.assertEqual(n, 35)
        self.assertEqual(seed.min(), 3)
        self.assertGreaterEqual(seed.max(), 19)
        out = io.StringIO()
        t = train(out, records)
        def risk(a):
            return aggregate(16, example(), a)[..., METRICS.index('vs_base')].mean()*32/35
        self.assertAlmostEqual(risk(t), min(risk(a) for a in [-1., *cuts]))
        row = next(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertAlmostEqual(float(row['vs_base']), risk(t))
        self.assertEqual(int(row['switched']), (cuts <= t).sum())

    def test_oracle_and_endpoints(self):
        self.assertTrue(set(TEST).isdisjoint(TRAIN))
        self.assertEqual(TRAIN, prior.TEST)
        _, terms = example()
        ref = prior.compare(*terms)
        for t in (-1., .24, 1.):
            y = compare(*terms, t)
            def metric(k):
                return y[:, METRICS.index(k)]
            np.testing.assert_allclose(metric('ceiling'), ref[:, prior.METRICS.index('matched_gain')])
            np.testing.assert_allclose(metric('vs_base'), metric('cost')-metric('benefit'))
            np.testing.assert_allclose(metric('vs_average')+metric('average_vs_base'),
                                       metric('vs_base'), atol=1e-14)
            self.assertTrue((metric('benefit') <= metric('ceiling')).all())
            if t == -1.:
                np.testing.assert_array_equal(metric('vs_base'), 0.)
            if t == 1.:
                np.testing.assert_array_equal(metric('vs_matched'), 0.)

    def test_capture_is_ratio_of_sums(self):
        data = np.zeros((8, 2, len(METRICS)))
        data[:, :, METRICS.index('ceiling')] = np.arange(1., 9.)[:, None]
        data[:, :, METRICS.index('vs_base')] = -1.
        out = io.StringIO()
        capture(out, data, draws=500)
        row = next(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertAlmostEqual(float(row['net_fraction']), 8/36)
        counts = np.random.default_rng(70506).multinomial(8, np.full(8, .125), size=500)
        upper = np.quantile(8/(counts @ np.arange(1., 9.)), .975)
        self.assertAlmostEqual(float(row['upper']), upper)
        with self.assertRaises(ValueError):
            capture(io.StringIO(), data*0, draws=10)
