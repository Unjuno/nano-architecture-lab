import csv
import io
import unittest

import numpy as np

import linear_read as original
from replicate_linear import (CONTROLS, METRICS, PATTERNS, TEST, aggregate, interaction,
                              joint_intervals, report)


class ReplicateLinearTest(unittest.TestCase):
    def test_joint_resampling(self):
        rng = np.random.default_rng(69024)
        v = rng.normal(size=(17, 8))
        center, se, c = joint_intervals(v, draws=1000)
        rng = np.random.default_rng(70506)
        counts = rng.multinomial(len(v), np.full(len(v), 1/len(v)), size=1000)
        sampled = np.stack([np.repeat(v, k, axis=0).mean(0) for k in counts])
        np.testing.assert_allclose(center, v.mean(0))
        np.testing.assert_allclose(se, v.std(0, ddof=1)/np.sqrt(len(v)))
        self.assertAlmostEqual(c, np.quantile(np.max(abs(sampled-center)/se, axis=1), .95))
        # A duplicated or sign-reversed contrast adds no new information.
        self.assertAlmostEqual(c, joint_intervals(np.c_[v, -v], draws=1000)[2])
        with self.assertRaises(ValueError):
            joint_intervals(np.zeros((4, 2)))

    def test_interaction_sign(self):
        data = np.zeros((2, 2, len(METRICS)))
        neither, power, signal, both = 10., 8., 7., 4.
        for key, loss in [('mean', neither), ('power', power), ('signal', signal)]:
            data[..., METRICS.index('vs_'+key)] = both-loss
        np.testing.assert_array_equal(interaction(data), -1.)

    def test_replication_matches_frozen_report(self):
        self.assertEqual(len(TEST), len(original.TEST))
        self.assertTrue(set(TEST).isdisjoint(original.TEST))
        rng = np.random.default_rng(69025)
        dest = np.column_stack([np.arange(240)%13, np.arange(240)%2,
                                np.arange(240)//2%2, np.arange(240)%4])
        pair = rng.normal(size=(6, 2, 240))
        means = rng.normal(size=(3, 1, 240))
        record = dest, (*pair[:2], *means, *pair[2:], np.full((1, 240), 11))
        records = [(13, record), (3, None)]
        out, joint, ref = io.StringIO(), io.StringIO(), io.StringIO()
        report(out, joint, records, .4)
        original.report(ref, records, .4)
        def rows(stream):
            return list(csv.DictReader(io.StringIO(stream.getvalue())))
        same = [r for r in rows(out) if r['metric']!='interaction']
        for a, b in zip(same, rows(ref), strict=True):
            for key in a:
                if key in ('pattern', 'metric'):
                    self.assertEqual(a[key], b[key])
                else:
                    self.assertAlmostEqual(float(a[key]), float(b[key]))
        data = np.concatenate([aggregate(n, r, .4) for n, r in records])
        self.assertEqual(len(rows(joint)), len(PATTERNS)*len(CONTROLS))
        for row in rows(joint):
            v = data[:, PATTERNS.index(row['pattern']), METRICS.index('vs_'+row['control'])]
            self.assertAlmostEqual(float(row['mean']), v.mean())
            radius = float(row['critical'])*v.std(ddof=1)/np.sqrt(len(v))
            self.assertAlmostEqual(float(row['lower']), v.mean()-radius)
            self.assertAlmostEqual(float(row['upper']), v.mean()+radius)
