import csv
import io
import itertools
import unittest

import numpy as np

from consensus_veto import RHOS, calibrate, choices, matched, report, scores
from correlation_veto import scores as reference, tables_for


class ConsensusTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(49800)
        self.levels = np.array([.76, .92, 1.15, 1.46])
        self.x = rng.random((6, 24, 8, 28, 4))
        self.x[..., 0] = rng.integers(4, size=self.x.shape[:-1])
        self.other = self.x.copy()
        self.other[..., 1:] = rng.random(self.x[..., 1:].shape)
        self.training = {r: calibrate(x, self.levels)
                         for r, x in zip(RHOS, [self.x, self.other], strict=True)}

    def test_nested_and_identical_tables(self):
        code = self.x[..., 0].astype(int)
        y = choices(code, self.training)
        self.assertTrue((y['both'] <= y['mean']).all())
        self.assertTrue((y['mean'] <= y['either']).all())
        same = choices(code, {r: self.training[.98] for r in RHOS})
        np.testing.assert_array_equal(same['both'], same['either'])

    def test_matched_controls_by_enumeration(self):
        loss = np.array([[1., -3., 7., 5.], [4., 5., 6., 7.]])
        pool = np.array([[True, True, False, True], [False]*4])
        draws = [sum(x) for x in itertools.combinations(loss[0, pool[0]], 2)]
        np.testing.assert_allclose(matched(loss, pool, np.array([2, 0])), [np.mean(draws), 0.])
        with self.assertRaises(ValueError):
            matched(loss, pool, np.array([2, 1]))

    def test_reference_and_inclusion_exclusion(self):
        y = scores(self.x, self.levels, self.training)
        ref = reference(self.x, self.levels, tables_for(.98, self.training))
        for key in ('mean', 'low', 'high'):
            np.testing.assert_allclose(y[key][..., :4], ref[key, 'band'][..., :4], atol=1e-14)
        np.testing.assert_allclose(y['both'][..., 2]+y['either'][..., 2],
                                   y['low'][..., 2]+y['high'][..., 2], atol=1e-14)
        np.testing.assert_allclose(y['mean'][..., 6], 0., atol=1e-14)

    def test_paired_endpoint_se_and_midpoint(self):
        out = io.StringIO()
        report(out, [self.x, self.other, self.x], self.levels, self.training)
        rows = {r['rho']: r for r in csv.DictReader(io.StringIO(out.getvalue()))
                if r['before']=='all' and r['method']=='both'}
        a, b = [scores(x, self.levels, self.training)['both'][:, -1, 5]
                for x in (self.x, self.other)]
        self.assertAlmostEqual(float(rows['endpoints']['vs_random_se']),
                               ((a+b)/2).std(ddof=1)/np.sqrt(len(a)))
        self.assertEqual(rows['0.95']['vs_random'], rows['0.98']['vs_random'])

    def test_outcome_breakdown_reconstructs_endpoint_average(self):
        from consensus_veto import breakdown
        out = io.StringIO()
        breakdown(out, self.x, self.other, self.levels, self.training)
        rows = [r for r in csv.DictReader(io.StringIO(out.getvalue())) if r['schedule']=='regular']
        for r in rows:
            self.assertEqual(int(r['count']), sum(int(r[k]) for k in
                             ('neither', 'low_only', 'high_only', 'both')))
        trial = [scores(x, self.levels, self.training)['both'][:, -1].mean(0)
                 for x in (self.x, self.other)]
        y = np.mean(trial, axis=0)
        self.assertAlmostEqual(float(rows[-1]['contribution']), y[2])
        self.assertAlmostEqual(sum(float(r['contribution']) for r in rows), y[2]-y[3])
