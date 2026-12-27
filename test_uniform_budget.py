import io
import csv
import unittest

import numpy as np

import gate_budget
import uniform_budget as model


class UniformBudgetTest(unittest.TestCase):
    def test_direct_squared_loss(self):
        residual = np.array([1., -2., .3, 1., -1.])
        shift = np.array([.5, .1, -.4, 0., .7])
        for k in (1, 2, 4):
            p = k/len(shift)
            data = np.array([[2*(residual[s]*shift[s]).sum(), (shift[s]**2).sum(), len(shift[s])]
                             for s in (slice(None, k), slice(k, None))])
            gap, gate, uniform, saving, subset, linear, quadratic = model.policies(data[None])[0]

            def loss(fraction):
                return ((residual+fraction*shift)**2-residual**2).mean()

            self.assertAlmostEqual(gate, loss(np.arange(len(shift)) < k))
            self.assertAlmostEqual(uniform, loss(p))
            self.assertAlmostEqual(saving, p*loss(1.)-loss(p))
            self.assertAlmostEqual(gap, subset+saving)
            self.assertAlmostEqual(gap, linear+quadratic)

    def test_no_curvature(self):
        data = np.array([[[2., 0., 1], [3., 0., 2]], [[0., 0., 1], [4., 0., 1]]])
        out = io.StringIO()
        model.report(out, io.StringIO(), data, range(2), evaluate=model.policies, metrics=model.METRICS)
        rows = {r['metric']: r for r in csv.DictReader(io.StringIO(out.getvalue()))}
        self.assertEqual(float(rows['random_minus_uniform']['mean']), 0.)
        self.assertAlmostEqual(float(rows['gate_minus_uniform']['mean']),
                               float(rows['gate_minus_random']['mean']))

    def test_fixed_sample(self):
        self.assertGreater(min(model.TEST), max(gate_budget.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
