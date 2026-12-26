import csv
import io
import unittest

import numpy as np

from centered_read import (AGES, FIELDS, LENGTH, RHOS, aggregate, coefficient, columns,
                           compare, conditional, gap, intervals, predictors, report)
from readout_strength import KEEP, trajectories


class CenteredTest(unittest.TestCase):
    def test_dense_gram_reference(self):
        rng = np.random.default_rng(61212)
        keys = trajectories(61212, *RHOS, 1, AGES[:1], durations=(LENGTH,))[0, 0]
        anchor = np.zeros((1, 1, 16))
        anchor[0, 0, 0] = 1.
        anchored = np.concatenate([anchor, keys], axis=1)
        corr = rng.uniform(-.7, .7, size=(1, LENGTH))
        # Deterministic vectors whose Gram matrix is E[V V^T].
        vectors = np.eye(LENGTH+1)
        for i, c in enumerate(corr[0], 1):
            vectors[i] = c*vectors[i-1]+np.sqrt(1-c*c)*vectors[i]
        reads = (keys @ (columns(anchored).swapaxes(-1, -2) @ vectors))[None]
        n = LENGTH-1-KEEP
        g = rng.random((1, n))*.4
        w, local, d = rng.random((3, 1, 28))
        d = (d-.5)/4
        b, f, _ = predictors(keys, reads, g, w, local, d)
        p = (reads[:, :, :n]**2).sum(-1)+.03**2
        s = (reads[:, :, :n]*vectors[1:n+1]).sum(-1)
        target = gap(g, w, local, d, p, s)[0]
        actual = conditional(anchored, corr, g, w, local, d)
        np.testing.assert_allclose(actual, (b, f, target), rtol=1e-11, atol=1e-15)

    def test_center_shift_and_oracle(self):
        rng = np.random.default_rng(61213)
        b, f, target, weak, full = rng.normal(size=(5, 2, 64))
        mb, mf, mean = rng.normal(size=(3, 1, 64))
        y = compare(1., b, f, mb, mf, mean, target, weak, full)
        flag = mean+f-mf < 0
        chosen = weak+flag*target
        for name, other in [('mean', mean), ('raw', f), ('power', mean+b-mb)]:
            delta = chosen-(weak+(other < 0)*target)
            np.testing.assert_allclose(y[:, FIELDS.index('vs_'+name)], delta.mean(0), atol=1e-14)
        self.assertTrue((y[:, -1] >= 0).all())
        z = compare(0., b, f, mb, mf, mean, target, weak, full)
        np.testing.assert_array_equal(z[:, FIELDS.index('vs_power')], 0.)

    def test_report(self):
        rng = np.random.default_rng(61214)
        dest = np.column_stack([np.arange(48)%13, np.arange(48)%2,
                                np.arange(48)%2, np.arange(48)%4])
        pair = rng.normal(size=(5, 2, 48))
        means = rng.normal(size=(3, 1, 48))
        record = dest, (*pair[:2], *means, *pair[2:])
        out = io.StringIO()
        report(out, [(13, record)], .4)
        y = aggregate(13, record, .4)[:, :, 0, :, FIELDS.index('vs_raw')].mean((1, 2))
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['pattern']=='step' and r['metric']=='vs_raw')
        self.assertAlmostEqual(float(row['mean']), y.mean())
        self.assertAlmostEqual(float(row['upper']), intervals(y[:, None])[0, 1])
        np.testing.assert_array_equal(aggregate(3, None, .4), 0.)

    def test_frozen_slope(self):
        s = 'sample,draws,beta\nmean,4,3\npooled,32,1.39\n'
        self.assertEqual(coefficient(io.StringIO(s)), 1.39)
        with self.assertRaises(ValueError):
            coefficient(io.StringIO(s+'pooled,32,0\n'))
