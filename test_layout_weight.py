import csv
import io
import unittest

import numpy as np

import layout_midpoint as prior
from centered_read import intervals
from layout_weight import (CONTROLS, METRICS, TEST, TRAIN, aggregate, blend, compare,
                           gap, statistics, train, weights)


def example():
    rng = np.random.default_rng(82824)
    dest = np.column_stack([np.arange(96)%16, np.arange(96)//16%2,
                            np.arange(96)//32%2, np.arange(96)%4])
    pred = rng.normal(size=(2, 2, 96))
    linear = rng.normal(size=(2, 96))
    q = rng.random((2, 96))
    return dest, (pred, linear, q)


class WeightTest(unittest.TestCase):
    def test_fit_and_agreement_exclusion(self):
        dest, (pred, linear, q) = example()
        split = (pred[0]<0) != (pred[1]<0)
        target = np.where(split, blend(pred, .37), 1e5)
        record = dest, (pred, target/.75-2.25*q, q)
        out = io.StringIO()
        w, naive = train(out, [(16, record)])
        self.assertAlmostEqual(w, .37)
        self.assertAlmostEqual(naive, .37**2/(.37**2+.63**2))
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual(int(rows[0]['disagreements']), split.sum())
        for row in rows:
            self.assertEqual(int(row['loo_one']), 0)
            self.assertAlmostEqual(float(row['residual_cosine']), -1.)
            self.assertAlmostEqual(float(row['loo_min']), .37)
            self.assertAlmostEqual(float(row['loo_max']), .37)
        with self.assertRaises(ValueError):
            weights(statistics(4, None))

    def test_residual_product_and_bounds(self):
        _, (pred, linear, q) = example()
        c, ee, rr, er, cross, square = statistics(16, example()).sum(0)
        self.assertAlmostEqual(cross, ee-er)
        self.assertAlmostEqual(square, ee+rr-2*er)
        np.testing.assert_array_equal(blend(pred, 0.), pred[0])
        np.testing.assert_array_equal(blend(pred, 1.), pred[1])
        self.assertTrue(np.all((blend(pred, .5)<0) == (pred.mean(0)<0)))
        with self.assertRaises(ValueError):
            blend(pred, 1.2)

    def test_direct_output(self):
        _, (pred, linear, q) = example()
        y = compare(pred, linear, q, .4, .6)
        def loss(t):
            return t*linear+t*t*q
        def choose(a):
            return np.where(a < 0, 1.5, .75)
        a = choose(blend(pred, .4))
        for k, w in zip(CONTROLS, (0., 1., .5, .6), strict=True):
            b = choose(blend(pred, w))
            np.testing.assert_allclose(y[:, METRICS.index('vs_'+k)], (loss(a)-loss(b)).mean(0),
                                       atol=1e-14)
        delta = loss(a)-loss(choose(pred).mean(0))
        np.testing.assert_allclose(y[:, METRICS.index('vs_midpoint')], delta.mean(0), atol=1e-14)
        np.testing.assert_allclose(gap(linear, q), loss(1.5)-loss(.75), atol=1e-14)
        tied = compare(pred, -2.25*q, q, .4, .6)
        np.testing.assert_array_equal(tied[:, METRICS.index('wrong')], 0.)

    def test_seed_report(self):
        from layout_weight import report
        self.assertTrue(set(TRAIN).isdisjoint(TEST))
        self.assertTrue((set(TEST)|set(TRAIN)).isdisjoint(prior.TEST))
        record = example()
        out = io.StringIO()
        report(out, [(16, record), (2, None)], .4, .6)
        y = aggregate(16, record, .4, .6)[:, :, METRICS.index('vs_average')]
        v = np.r_[y[:, 1]-y[:, 0], 0., 0.]
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['pattern']=='pulse_minus_step' and r['metric']=='vs_average')
        self.assertAlmostEqual(float(row['mean']), v.mean())
        self.assertAlmostEqual(float(row['upper']), intervals(v[:, None])[0, 1])
