import csv
import io
import unittest

import numpy as np

from cap_neighbor import (CAP, CHECK, FIELDS, TEST, TRAIN, aggregate, diagnostic, estimate,
                          intervals, report, weights)
from fit_neighbor import GRID, fit


class CapTest(unittest.TestCase):
    def test_redistribution_and_scale(self):
        x = np.array([200., 20., 3., 1., 0.])
        for scale in (1., 1e-20, 1e10):
            w = weights(scale*x, .4)
            np.testing.assert_allclose(w, [.4, .4, .15, .05, 0.])
            self.assertAlmostEqual(w.sum(), 1.)
        with self.assertRaises(ValueError):
            weights(x, .19)

    def test_reference_and_removal(self):
        rng = np.random.default_rng(59600)
        stats = rng.lognormal(size=(128, 2+len(GRID)))
        self.assertAlmostEqual(estimate(stats, 1.), fit(stats)['paired'])
        beta, maximum, _, _, _, _, change, flips = diagnostic(stats, CAP)
        self.assertLessEqual(maximum, CAP)
        loo = [estimate(np.delete(stats, i, axis=0), CAP) for i in range(len(stats))]
        self.assertAlmostEqual(change, max(abs(x-beta) for x in loo))
        self.assertEqual(flips, 0)
        self.assertTrue(set(TEST).isdisjoint(set(TRAIN) | set(CHECK)))

    def test_exact_boundary_and_common_slope(self):
        stats = np.column_stack([np.arange(51.)*-2, np.arange(51.)])
        np.testing.assert_allclose(weights(stats[:, 1], CAP)[1:], CAP)
        self.assertAlmostEqual(estimate(stats, CAP), -2.)

    def test_paired_output_intervals(self):
        rng = np.random.default_rng(59601)
        stats = rng.lognormal(size=(128, 2))
        dest = np.column_stack([np.arange(24)%8, np.arange(24)%2,
                                np.arange(24)%2, np.arange(24)%4])
        b, f, p, l, q = rng.normal(size=(5, 2, 24))
        record = dest, (b, f, p, l, q, l+q)
        out = io.StringIO()
        report(out, [(8, record)], stats)
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['before']=='both' and r['pattern']=='step' and r['age']=='all')
        a, z = [aggregate(8, record, estimate(stats, c)) for c in (CAP, 1.)]
        loss = (a-z)[:, :, 0, :, FIELDS.index("vs_none")].mean((1, 2))
        self.assertAlmostEqual(float(row['vs_uncapped']), loss.mean())
        self.assertAlmostEqual(float(row['vs_uncapped_upper']), intervals(loss[:, None])[0, 1])
