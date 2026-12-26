import csv
import io
import unittest

import numpy as np

import centered_read as prior
from replicate_read import TEST as REPLICATION
from shrink_read import (METRICS, TEST, TRAIN, aggregate, compare, fit, report,
                         sufficient, train)


def toy():
    rng = np.random.default_rng(64224)
    dest = np.column_stack([np.arange(96)%16, np.arange(96)//16%2,
                            np.arange(96)//8%2, np.arange(96)%4])
    b, f, y, weak, full = rng.normal(size=(5, 2, 96))
    mb, mf, mean = rng.normal(size=(3, 1, 96))
    return dest, (b, f, mb, mf, mean, y, weak, full)


class ShrinkTest(unittest.TestCase):
    def test_fit_and_deletions(self):
        dest, terms = toy()
        b, f, mb, mf, mean, *_ = terms
        x = 1.3*(f-mf)-.3*(b-mb)
        terms = (*terms[:5], mean+.36*x, *terms[6:])
        stats = sufficient(16, (dest, terms), 1.3)
        np.testing.assert_allclose(stats[:, 1], np.bincount(dest[:, 0], (x*x).mean(0)))
        out = io.StringIO()
        self.assertAlmostEqual(train(out, [(16, (dest, terms))], 1.3), .36)
        for row in csv.DictReader(io.StringIO(out.getvalue())):
            self.assertAlmostEqual(float(row['loo_min']), .36)
            self.assertAlmostEqual(float(row['loo_max']), .36)
        self.assertEqual(fit(np.array([[3., 2.]])), (1.5, 1.))
        self.assertEqual(fit(np.array([[-3., 2.]])), (-1.5, 0.))
        with self.assertRaises(ValueError):
            fit(sufficient(3, None, 1.))

    def test_endpoints(self):
        record = toy()
        mean = aggregate(16, record, 1.39, 0.)
        unit = aggregate(16, record, 1.39, 1.)
        reference = prior.aggregate(16, record, 1.39).mean((1, 3))
        for key in ('active', 'strong', 'changed_mean', 'vs_mean', 'vs_swap',
                    'mse_vs_mean', 'regret'):
            np.testing.assert_allclose(unit[..., METRICS.index(key)],
                                       reference[..., prior.FIELDS.index(key)])
        for data, name in [(unit, 'unit'), (mean, 'mean')]:
            for prefix in ('vs_', 'changed_', 'mse_vs_'):
                np.testing.assert_array_equal(data[..., METRICS.index(prefix+name)], 0.)
        np.testing.assert_array_equal(aggregate(4, None, 1., .3), 0.)

    def test_direct_loss(self):
        _, terms = toy()
        b, f, mb, mf, m, y, weak, full = terms
        x = .7*(f-mf)+.3*(b-mb)
        def loss(a):
            return weak+((m+a*x) < 0)*y
        result = compare(.7, .2, terms)
        for a, name in [(0., 'mean'), (1., 'unit')]:
            np.testing.assert_allclose(result[:, METRICS.index('vs_'+name)],
                                       (loss(.2)-loss(a)).mean(0), atol=1e-14)
        self.assertTrue((result[:, METRICS.index('regret')] >= 0.).all())

    def test_holdout_and_report(self):
        self.assertTrue(set(TEST).isdisjoint(TRAIN))
        self.assertTrue((set(TEST)|set(TRAIN)).isdisjoint(set(prior.TEST)|set(REPLICATION)))
        record = toy()
        out = io.StringIO()
        report(out, [(16, record), (2, None)], .7, .2)
        v = aggregate(16, record, .7, .2)[..., METRICS.index('vs_unit')]
        diff = np.r_[v[:, 1]-v[:, 0], 0., 0.]
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['pattern']=='pulse_minus_step' and r['metric']=='vs_unit')
        self.assertAlmostEqual(float(row['mean']), diff.mean())
        self.assertAlmostEqual(float(row['lower']), prior.intervals(diff[:, None])[0, 0])
