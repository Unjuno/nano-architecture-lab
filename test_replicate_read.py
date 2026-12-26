import csv
import io
import unittest

import numpy as np

from centered_read import TEST as PRIOR, compare
from replicate_read import (FIELDS, METRICS, TEST, contrasts, intervals, report, summarize,
                            switch_cost)


class ReplicationTest(unittest.TestCase):
    def test_independent_switch_cost(self):
        # Enumerate all ordered iid pairs, including identical outcomes.
        i, j = np.indices((4, 4)).reshape(2, -1)
        x = np.array([-4., -1., 2., 3.])[[i, j]]
        y = np.array([-2., 5., 1., 2.])[[i, j]]
        for sign in (-1, 1):
            mean = sign*y.mean()
            z = np.zeros_like(x)
            args = (0., x, z, 0., 0., mean)
            cost = switch_cost(*args)
            swap_policy = (mean+x[::-1] < 0).astype(float)
            penalty = ((swap_policy-(mean < 0))*sign*y).mean()
            self.assertAlmostEqual(cost.mean(), penalty)
            data = compare(*args, sign*y, z, z)
            self.assertAlmostEqual(data[:, FIELDS.index('vs_mean')].mean(),
                                   data[:, FIELDS.index('vs_swap')].mean()+cost.mean())

    def test_paired_interaction(self):
        rng = np.random.default_rng(62424)
        data = rng.normal(size=(40, 2, len(METRICS)))
        data[:, 1] = data[:, 0]+.5
        np.testing.assert_allclose(contrasts(data)[:, 2], .5)
        self.assertTrue(set(TEST).isdisjoint(PRIOR))
        self.assertEqual(len(TEST), 1024)
        np.testing.assert_array_equal(summarize(5, None, 1.), 0.)

    def test_clustered_report(self):
        rng = np.random.default_rng(62425)
        dest = np.column_stack([np.arange(80)%15, np.arange(80)%2,
                                np.arange(80)//2%2, np.arange(80)%4])
        pair = rng.normal(size=(5, 2, 80))
        means = rng.normal(size=(3, 1, 80))
        record = dest, (*pair[:2], *means, *pair[2:])
        out = io.StringIO()
        report(out, [(15, record), (3, None)], .7)
        data = summarize(15, record, .7)
        v = np.r_[np.diff(data[..., METRICS.index('vs_mean')], axis=1).ravel(), [0.]*3]
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['pattern']=='pulse_minus_step' and r['metric']=='vs_mean')
        self.assertAlmostEqual(float(row['mean']), v.mean())
        self.assertAlmostEqual(float(row['upper']), intervals(v[:, None])[0, 1])
        self.assertAlmostEqual(float(row['loo_min']), (v.sum()-v.max())/17)
        self.assertEqual(int(row['negative_seeds']), (v < 0).sum())
