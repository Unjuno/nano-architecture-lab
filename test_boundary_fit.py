import csv
import io
import unittest

import numpy as np

from boundary_fit import (METRICS, TEST, TRAIN, aggregate, events, optimum, report,
                          train, transitions)
from centered_read import intervals
from switch_fit import TEST as PREVIOUS
from test_switch_fit import example


class BoundaryTest(unittest.TestCase):
    def test_strict_sign_and_rounding(self):
        mean = np.array([0., -.5, .5, -1., 1., -.1, .1])
        x = np.array([-1., 1., -1., 1., -1.01, .3, -.3])
        cuts = transitions(mean, x)
        np.testing.assert_array_equal(mean+cuts*x < 0, mean >= 0)
        np.testing.assert_array_equal(mean+np.nextafter(cuts, 0.)*x < 0, mean < 0)
        self.assertEqual(cuts[0], np.nextafter(0., 1.))
        self.assertEqual(cuts[1], .5)
        self.assertEqual(cuts[2], np.nextafter(.5, 1.))
        self.assertEqual(cuts[3], 1.)
        with self.assertRaises(ValueError):
            transitions([.5], [-.5])

    def test_coincident_changes_and_singleton(self):
        c = np.array([.3, .3, .5, np.nextafter(.5, 1.)])
        d = np.array([-10., 11., -3., 4.])
        self.assertEqual(optimum(c, d), (.5, .5, .5, -2.))
        self.assertEqual(optimum([], []), (0., 0., 1., 0.))
        with self.assertRaises(ValueError):
            optimum(c[::-1], d)

    def test_scan_against_direct_decisions(self):
        records = [(3, None), (10, example()), (10, example())]
        n, seed, cuts, delta = events(records, .7)
        self.assertEqual(n, 23)
        self.assertEqual(seed.min(), 3)
        self.assertGreaterEqual(seed.max(), 13)
        a, lo, hi, _ = optimum(cuts, delta)
        def risk(alpha):
            return aggregate(10, records[1][1], .7, alpha)[..., METRICS.index('vs_mean')].mean()
        best = min(risk(t) for t in np.r_[0., cuts, 1.])
        for t in (lo, a, hi):
            self.assertAlmostEqual(risk(t), best)
        out = io.StringIO()
        self.assertEqual(train(out, records, .7), a)
        row = next(csv.DictReader(io.StringIO(out.getvalue())))
        for name, t in [('vs_mean', 0.), ('vs_half', .5), ('vs_unit', 1.)]:
            self.assertAlmostEqual(float(row[name]), (best-risk(t))*20/23)

    def test_holdout_and_interval(self):
        self.assertTrue(set(TEST).isdisjoint(set(TRAIN)|set(PREVIOUS)))
        record = example()
        out = io.StringIO()
        report(out, [(10, record), (2, None)], .7, .8)
        y = aggregate(10, record, .7, .8)
        v = np.r_[y[:, 1, METRICS.index('vs_half')], 0., 0.]
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['pattern']=='pulse' and r['metric']=='vs_half')
        self.assertAlmostEqual(float(row['mean']), v.mean())
        self.assertAlmostEqual(float(row['upper']), intervals(v[:, None])[0, 1])
