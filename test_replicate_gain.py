import csv
import io
import unittest

import numpy as np

import fitted_gain
import replicate_gain as model
from test_rescore_gain import example


class GainReplicationTest(unittest.TestCase):
    def test_fresh_and_complete(self):
        self.assertEqual(len(model.TEST), 4*model.BLOCK)
        for seeds in (fitted_gain.TRAIN, fitted_gain.TEST, model.individual.TEST, model.fixed.TEST):
            self.assertTrue(set(model.TEST).isdisjoint(seeds))
        with self.assertRaises(ValueError):
            model.report(io.StringIO(), [(model.BLOCK, None)], 5.)

    def test_raw_loss_and_sign(self):
        args = example()
        args[0][0, 3] = -11.
        dest = np.zeros((4, 4), dtype=int)
        dest[:, 0] = [0, 0, 1, 1]
        dest[:, 2] = [0, 1, 0, 1]
        result = model.paired(2, (dest, args), 5.)
        pred = args[0]
        keep = pred < -5.
        reduce = keep & (pred > -10.)
        full = keep*5.
        individual = np.where(reduce, -pred/2, full)
        fixed = np.where(reduce, 3.75, full)
        def loss(t):
            return (1+.1*t-args[-1][..., 0])**2
        norm = model.fixed.COUNT*len(model.fixed.RHOS)*len(model.fixed.AGES)
        for k, t in zip(model.PRIMARY, (fixed, full)):
            actual = result[..., model.METRICS.index(k)]*norm
            expected = (loss(individual)-loss(t)).mean(0).reshape(2, 2)
            np.testing.assert_allclose(actual, expected, atol=1e-14)
        np.testing.assert_array_equal(model.paired(2, None, 5.), 0.)

    def test_joint_band_uses_same_seed_counts(self):
        values = np.random.default_rng(120).normal(size=(20, 7))
        primary = np.array([True, False, True, True, False, True, False])
        se, intervals, critical = model.bootstrap(values, primary, draws=400, batch=39)
        counts = np.random.default_rng(70506).multinomial(20, np.full(20, .05), size=400)
        samples = counts @ values/20
        np.testing.assert_allclose(intervals, np.quantile(samples, [.025, .975], axis=0))
        standardized = (samples-values.mean(0))/(values.std(0, ddof=1)/np.sqrt(20))
        self.assertAlmostEqual(critical, np.quantile(abs(standardized[:, primary]).max(1), .95))
        with self.assertRaises(ValueError):
            model.bootstrap(values*0, primary, draws=10)

    def test_report_alignment(self):
        data = np.random.default_rng(120).normal(size=(32, 2, len(model.METRICS)))
        out = io.StringIO()
        model.summarize(out, data, draws=100)
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual(sum(bool(r['joint_lower']) for r in rows), 4)
        for r in rows:
            i = model.METRICS.index(r['metric'])
            v = {'step': data[:, 0, i], 'pulse': data[:, 1, i],
                 'pulse_minus_step': data[:, 1, i]-data[:, 0, i]}[r['pattern']]
            self.assertAlmostEqual(float(r['mean']), v.mean())
            self.assertAlmostEqual(float(r['quarter_4']), v[-8:].mean())
            joint = r['pattern'] != 'pulse_minus_step' and r['metric'] in model.PRIMARY
            self.assertEqual(bool(r['joint_upper']), joint)
