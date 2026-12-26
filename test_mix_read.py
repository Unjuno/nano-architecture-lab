import csv
import io
import unittest

import numpy as np

import linear_read as linear
from centered_read import intervals
from mix_read import (METRICS, TEST, TRAIN, aggregate, compare, endpoints, report,
                      score, stats, train)
from replicate_linear import TEST as REPLICATION


def example():
    rng = np.random.default_rng(70824)
    dest = np.column_stack([np.arange(256)%16, np.arange(256)//16%2,
                            np.arange(256)//32%2, np.arange(256)%4])
    b, f, y, p, vector, dot = rng.normal(size=(6, 2, 256))
    mb, mf, mean = rng.normal(size=(3, 1, 256))
    return dest, (b, f, mb, mf, mean, y, p, vector, dot, np.full((1, 256), 11))


class MixTest(unittest.TestCase):
    def test_pooled_fit(self):
        dest, terms = example()
        a, b = endpoints(terms, .7)
        target = .64*a+.36*b
        record = dest, (*terms[:5], target, *terms[6:])
        out = io.StringIO()
        self.assertAlmostEqual(train(out, [(16, record)], .7), .36)
        for row in csv.DictReader(io.StringIO(out.getvalue())):
            self.assertAlmostEqual(float(row['loo_min']), .36)
            self.assertAlmostEqual(float(row['loo_max']), .36)
        np.testing.assert_array_equal(stats(5, None, .7), 0.)
        with self.assertRaises(ValueError):
            train(io.StringIO(), [(16, None)], .7)

    def test_shared_power_and_endpoints(self):
        _, terms = example()
        base, f, mb, mf, m, target, p = terms[:7]
        a, b = endpoints(terms, 1.3)
        power = m+(base-mb)
        correction = 1.3*((f-base)-(mf-mb))
        np.testing.assert_allclose(score(a, b, .4), power+.6*correction+.4*(p-power), atol=1e-14)
        np.testing.assert_array_equal(score(a, b, 1.), p)
        ref = linear.compare(1.3, *terms)
        for alpha, label in [(0., 'neighbor'), (1., 'linear'), (.5, 'half')]:
            result = compare(terms, 1.3, alpha)
            np.testing.assert_array_equal(result[:, METRICS.index('vs_'+label)], 0.)
            np.testing.assert_allclose(result[:, METRICS.index('linear_vs_neighbor')],
                                       ref[:, linear.METRICS.index('vs_neighbor')])

    def test_partition_and_decisions(self):
        _, terms = example()
        result = compare(terms, .7, .3)
        def metric(name):
            return result[:, METRICS.index(name)]
        np.testing.assert_array_equal(metric('disagree'),
                                      metric('changed_linear')+metric('changed_neighbor'))
        np.testing.assert_allclose(metric('mse_vs_linear'), metric('mse_vs_linear_disagree')
                                   +metric('mse_vs_linear_agree'))
        np.testing.assert_allclose(metric('vs_neighbor')-metric('vs_linear'),
                                   metric('linear_vs_neighbor'), atol=1e-14)
        self.assertTrue((metric('regret') >= 0.).all())

    def test_independent_evaluation(self):
        self.assertTrue(set(TEST).isdisjoint(TRAIN))
        self.assertTrue((set(TEST)|set(TRAIN)).isdisjoint(set(REPLICATION)|set(linear.TEST)))
        record = example()
        out = io.StringIO()
        report(out, [(16, record), (3, None)], .7, .3)
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['pattern']=='pulse' and r['metric']=='vs_linear')
        data = aggregate(16, record, .7, .3)
        y = np.r_[data[:, 1, METRICS.index('vs_linear')], 0., 0., 0.]
        self.assertAlmostEqual(float(row['mean']), y.mean())
        self.assertAlmostEqual(float(row['upper']), intervals(y[:, None])[0, 1])
