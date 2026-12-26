import csv
import io
import unittest
from unittest.mock import patch

import numpy as np

import fit_top_gain as model
from test_rescore_gain import example


def cases():
    args = example()
    args[0][:] = [[-11., -10., -6., -3.], [-8., -12., -11., 1.]]
    args[4][:, 0] = [-.15, .15, .05, .1]
    return args


class TopGainTest(unittest.TestCase):
    def test_fitted_risk_matches_bounded_loss(self):
        self.assertTrue(set(model.TEST).isdisjoint(model.TRAIN))
        args = cases()
        dest = np.zeros((4, 4), dtype=int)
        dest[:, 0] = np.arange(4)
        records = [(4, (dest, args))]
        out = io.StringIO()
        with patch.object(model, 'TRAIN', range(4)):
            gains = model.train(out, records, 5.)
        rows = [r for r in csv.DictReader(io.StringIO(out.getvalue())) if r['sample'] == 'all']
        pred, _, *terms = args
        for t, mask, row in zip(gains, [pred <= -10., pred < -5.], rows, strict=True):
            def risk(x):
                return (mask*model.bounded_loss(x, *terms)[0]).mean(0).sum()
            norm = 4*model.COUNT*len(model.PATTERNS)*len(model.RHOS)*len(model.AGES)
            self.assertAlmostEqual(float(row['vs_none'])*norm, risk(t))
            for x in np.linspace(0., 25., 101):
                self.assertLessEqual(risk(t), risk(x)+1e-13)

    def test_routing_and_clipping(self):
        args = cases()
        m = dict(zip(model.METRICS, model.compare(np.zeros(4, int), *args,
                                                 scale=5., gains=(9., 6.)).T, strict=True))
        pred, _, _, u, d, _, b = args
        def loss(t):
            return (np.clip(u+t[..., None]*d, 0., 2.)-b).squeeze(-1)**2
        def gains(high, low):
            return np.where(pred <= -10., high, np.where(pred < -5., low, 0.))
        y = loss(gains(9., 4.375))
        for key, ref in [('vs_125', gains(5.625, 4.375)), ('vs_uniform', gains(9., 9.)),
                         ('vs_refit', gains(6., 6.)), ('vs_four', gains(5., 4.375))]:
            np.testing.assert_allclose(m[key], (y-loss(ref)).mean(0), atol=1e-14)
        np.testing.assert_array_equal(m['top_lower'], [.5, 0., 0., 0.])
        np.testing.assert_array_equal(m['top_upper'], [0., 1., 0., 0.])
        np.testing.assert_allclose(m['vs_125'], m['clipped_vs_125']+m['unclipped_vs_125'])
        np.testing.assert_allclose(m['vs_refit'], m['vs_uniform']-m['refit_vs_uniform'], atol=1e-14)
        self.assertTrue(np.any(m['vs_extrapolation'] != 0))

    def test_train_test_boundary(self):
        with self.assertRaises(ValueError):
            model.train(io.StringIO(), [(1, None)], 5.)
        with self.assertRaises(ValueError):
            model.report(io.StringIO(), [(1, None)], 5., (9., 6.))
        np.testing.assert_array_equal(model.aggregate(2, None, 5., (9., 6.)), 0.)
