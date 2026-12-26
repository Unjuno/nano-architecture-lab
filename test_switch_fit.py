import csv
import io
import unittest

import numpy as np

import shrink_read as prior
from centered_read import intervals
from switch_fit import (METRICS, TEST, TRAIN, aggregate, compare, report, stats,
                        switchable, train)


def example():
    rng = np.random.default_rng(65424)
    dest = np.column_stack([np.arange(80)%10, np.arange(80)//10%2,
                            np.arange(80)//20%2, np.arange(80)%4])
    b, f, y, weak, full = rng.normal(size=(5, 2, 80))
    mb, mf, mean = rng.normal(size=(3, 1, 80))
    return dest, (b, f, mb, mf, mean, y, weak, full)


class SwitchTest(unittest.TestCase):
    def test_boundary(self):
        mean = np.array([-1., 0., 1., 0., -1.])
        x = np.array([1., -1., -1., 1., .5])
        mask = switchable(mean, x)
        np.testing.assert_array_equal(mask, [True, True, False, False, False])
        for a in np.linspace(0., 1., 21):
            np.testing.assert_array_equal((mean+a*x)[~mask] < 0, mean[~mask] < 0)

    def test_selection_per_draw(self):
        record = example()
        b, f, mb, mf, m, y, *_ = record[1]
        x = .3*(b-mb)+.7*(f-mf)
        mask = (m < 0) != (m+x < 0)
        self.assertTrue((mask[0] != mask[1]).any())
        data = stats(10, record, .7)
        np.testing.assert_allclose(data[:, 0, :2]/2, prior.sufficient(10, record, .7))
        self.assertEqual(data[:, 1, 2].sum(), mask.sum())
        expected = (x[mask]@(y-m)[mask])/(x[mask]@x[mask])
        out = io.StringIO()
        _, alpha = train(out, [(10, record)], .7)
        row = list(csv.DictReader(io.StringIO(out.getvalue())))[1]
        self.assertAlmostEqual(float(row['unconstrained']), expected)
        self.assertAlmostEqual(alpha, np.clip(expected, 0., 1.))

    def test_partition_and_direct_losses(self):
        _, terms = example()
        result = compare(terms, .7, .8, .4)
        def metric(name):
            return result[:, METRICS.index(name)]
        for label in ('half', 'fit'):
            prefix = label+'_mse_'
            np.testing.assert_allclose(metric(prefix+'switch')+metric(prefix+'same'),
                                       metric(prefix+'total'), atol=1e-14)
        def ref(a, key):
            return prior.compare(.7, a, terms)[:, prior.METRICS.index(key)]
        np.testing.assert_allclose(metric('vs_all'), ref(.4, 'vs_mean')-ref(.8, 'vs_mean'))
        np.testing.assert_allclose(metric('half_mse_total'), ref(.5, 'mse_vs_mean'))
        np.testing.assert_array_equal(compare(terms, .7, 1., 1.)[:, METRICS.index('vs_all')], 0.)

    def test_report_and_holdout(self):
        self.assertTrue(set(TEST).isdisjoint(set(TRAIN)|set(prior.TEST)))
        record = example()
        out = io.StringIO()
        report(out, [(10, record), (2, None)], .7, .8, .4)
        y = aggregate(10, record, .7, .8, .4)
        v = np.r_[y[:, 0, METRICS.index('half_mse_difference')], 0., 0.]
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['pattern']=='step' and r['metric']=='half_mse_difference')
        self.assertAlmostEqual(float(row['mean']), v.mean())
        self.assertAlmostEqual(float(row['upper']), intervals(v[:, None])[0, 1])
