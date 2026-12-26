import csv
import io
import unittest

import numpy as np

import half_reduction as model
import replicate_gain
import retained_gain
from test_rescore_gain import example


class HalfReductionTest(unittest.TestCase):
    def test_direct_loss_and_decomposition(self):
        args = example()
        pred = args[0]
        pred[0, 3] = -11.
        m = dict(zip(model.METRICS, model.compare(*args, scale=5.).T, strict=True))
        full = np.array([[5., 2.5, 0., 5.], [1.5, 5., 2., 0.]])
        individual = np.array([[3., 2.5, 0., 5.], [1.5, 4., 2., 0.]])
        half = (full+individual)/2
        def loss(t):
            return (1+.1*t-args[-1][..., 0])**2
        def predicted(t):
            return t*(pred+t*args[1])
        for k, t in [('full', full), ('individual', individual)]:
            np.testing.assert_allclose(m['vs_'+k], (loss(half)-loss(t)).mean(0), atol=1e-14)
            np.testing.assert_allclose(m['predicted_vs_'+k], (predicted(half)-predicted(t)).mean(0))
            derivative = .2*(1+.1*t-args[-1][..., 0])*(individual-full)
            np.testing.assert_allclose(m['slope_'+k], derivative.mean(0), atol=1e-14)
        np.testing.assert_allclose(m['vs_individual'], m['benefit_removed']-m['cost_removed'])
        np.testing.assert_allclose(m['vs_full'], m['cost']-m['benefit'])
        old = retained_gain.compare(np.arange(4), *args, scale=5.)
        for k, label in [('vs_117', 'vs_full'), ('benefit', 'benefit'), ('cost', 'cost')]:
            np.testing.assert_allclose(m['individual_'+label], old[:, retained_gain.METRICS.index(k)])

    def test_equal_endpoint_losses(self):
        args = example()
        args[-1][0, 0, 0] = 1.4
        args[-1][1, 1, 0] = 1.45
        m = dict(zip(model.METRICS, model.compare(*args, scale=5.).T))
        np.testing.assert_array_equal(m['beats_both'], m['reduced'])
        np.testing.assert_allclose(m['vs_full'], -m['curvature_gain'], atol=1e-14)
        np.testing.assert_allclose(m['vs_individual'], -m['curvature_gain'], atol=1e-14)
        with self.assertRaises(ValueError):
            model.compare(*args, scale=12.)

    def test_paired_report(self):
        self.assertTrue(set(model.TEST).isdisjoint(replicate_gain.TEST))
        self.assertEqual(len(model.TEST), 4*model.BLOCK)
        with self.assertRaises(ValueError):
            model.report(io.StringIO(), [(1, None)], 5.)
        np.testing.assert_array_equal(model.aggregate(4, None, 5.), 0.)
        out = io.StringIO()
        data = np.random.default_rng(121).normal(size=(32, 2, len(model.METRICS)))
        model.summarize(out, data, draws=200, metrics=model.METRICS, primary_metrics=model.PRIMARY)
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        joint = {(r['metric'], r['pattern']) for r in rows if r['joint_lower']}
        self.assertEqual(joint, {(k, p) for k in model.PRIMARY for p in model.PATTERNS})
