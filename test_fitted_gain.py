import csv
import io
import unittest

import numpy as np

import fitted_gain as model


class FittedGainTest(unittest.TestCase):
    def test_nonconvex_and_flat_pieces(self):
        # The first local minimum is followed by a downward slope jump at saturation.
        knots = np.array([1., 5.])
        t, loss = model.optimum(knots, np.array([[5., 1.], [-6., 1.]]))
        self.assertEqual((t, loss), (3., -3.))
        self.assertEqual(model.optimum(knots, np.zeros((2, 2))), (0., 0.))
        self.assertEqual(model.optimum(knots, np.array([[-1., 0.], [-1., 0.]])), (5., -6.))
        self.assertEqual(model.optimum(np.array([]), np.empty((0, 2))), (0., 0.))

    def test_grouped_risk_matches_direct(self):
        self.assertTrue(set(model.TRAIN).isdisjoint(model.TEST))
        rng = np.random.default_rng(114)
        dest = np.column_stack([np.arange(16)%8, np.zeros(16, int),
                                np.arange(16)//8, np.zeros(16, int)])
        w, local, d = rng.random((3, 16, 3))
        local += .5
        d = (d-.5)/2
        d[:, 0] = 0.
        a, b = rng.random((2, 2, 16, 3))
        p = rng.normal(size=(2, 16))
        record = dest, (p, np.zeros_like(p), w, local, d, a, b)
        records = [(4, None), (8, record), (8, record)]
        knots, terms = model.coefficients(records)
        out = io.StringIO()
        scale = model.train(out, records)
        row = next(csv.DictReader(io.StringIO(out.getvalue())))
        def risk(t):
            data = np.concatenate([model.aggregate(n, r, t) for n, r in records])
            return data[..., model.METRICS.index('vs_none')].mean()
        norm = 20*model.COUNT*len(model.RHOS)*len(model.AGES)*len(model.PATTERNS)
        self.assertAlmostEqual(risk(scale)*norm, float(row['vs_none'])*norm)
        for t in (0., 2.5, 4., scale, 10., 100., *knots):
            x = np.minimum(knots, t)
            linear, q = terms.sum(0).T
            self.assertAlmostEqual(risk(t)*norm, (x*(linear+x*q)).sum())
            self.assertLessEqual(risk(scale), risk(t)+1e-14)
        m = dict(zip(model.METRICS, model.compare(*record[1], scale=scale).T))
        np.testing.assert_allclose(m['vs_four'], m['cost']-m['benefit'], atol=1e-14)
        np.testing.assert_allclose(m['vs_previous'], m['vs_four']+m['four_vs_previous'], atol=1e-14)
