import csv
import io
import unittest

import numpy as np

from fit_neighbor import (FIELDS, GRID, TEST, TRAIN, aggregate, coefficients, compare, fit, intervals,
                          report, score, training_stats)
from neighbor_read import compare as reference


class CoefficientTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(58800)
        b, f, p, l, q = rng.normal(size=(5, 2, 24))
        self.terms = b, f, p, l, q, l+q
        self.dest = np.column_stack([np.arange(24)%8, np.arange(24)%2,
                                     np.arange(24)%2, np.arange(24)%4])

    def test_fit_recovers_planted_coefficient(self):
        b, f, p, _, _, _ = self.terms
        # Shared additive record effects cancel only after pairing.
        target = b+2*(f-b)+np.arange(24)[None]
        linear = target/.75
        terms = b, f, p, linear, np.zeros_like(b), linear
        stats = training_stats(8, (self.dest, terms))
        self.assertAlmostEqual(fit(stats)['paired'], 2.)
        rev = tuple(t[::-1] for t in terms)
        np.testing.assert_allclose(training_stats(8, (self.dest, rev)), stats)
        self.assertTrue(set(TRAIN).isdisjoint(TEST))

    def test_direct_grid_and_empty(self):
        b, f, _, linear, q, _ = self.terms
        risk = []
        for beta in GRID:
            t = np.where(score(b, f, beta) < 0, 1.5, .75)
            risk.append((linear*t+q*t**2).mean())
        stats = training_stats(8, (self.dest, self.terms))
        self.assertEqual(fit(stats)['grid'], GRID[np.argmin(risk)])
        self.assertEqual(fit(training_stats(8, None)), {'paired': 0., 'grid': 0.})

    def test_reproduce_both_reference_decisions(self):
        old = reference(*self.terms)
        y = compare(1., *self.terms)
        np.testing.assert_allclose(y[:, [0, 1, 2, 4, 6, 7, 8]], old[:, [0, 1, 3, 5, 4, 7, 8]])
        np.testing.assert_array_equal(y[:, [3, 5, 10]], 0.)
        np.testing.assert_array_equal(compare(0., *self.terms)[:, [2, 4, 9]], 0.)

    def test_report_pairs_seeds_before_resampling(self):
        batches = [(8, (self.dest, self.terms)), (2, None)]
        out = io.StringIO()
        report(out, batches, {'paired': .4})
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['before']=='both' and r['pattern']=='step' and r['age']=='all')
        data = np.concatenate([aggregate(n, r, .4) for n, r in batches])
        for key in ('vs_power', 'vs_fixed', 'mse_vs_fixed'):
            sample = data[:, :, 0, :, FIELDS.index(key)].mean((1, 2))
            self.assertAlmostEqual(float(row[key]), sample.mean())
            self.assertAlmostEqual(float(row[key+'_lower']), intervals(sample[:, None])[0, 0])

    def test_delete_one_diagnostics(self):
        stats = training_stats(8, (self.dest, self.terms))
        out = io.StringIO()
        coefficients(out, stats)
        row = next(csv.DictReader(io.StringIO(out.getvalue())))
        loo = [fit(np.delete(stats, i, axis=0))['paired'] for i in range(len(stats))]
        self.assertAlmostEqual(float(row['leave_one_out_min']), min(loo))
        self.assertAlmostEqual(float(row['leave_one_out_max']), max(loo))
        self.assertEqual(int(row['sign_flips']), sum(x*fit(stats)['paired'] < 0 for x in loo))
