import csv
import io
import unittest

import numpy as np

import absolute_output_loss as model
import paired_output_loss
from test_slope_mixture import examples


class AbsoluteLossTest(unittest.TestCase):
    def test_before_averaging(self):
        positive, negative = model.magnitudes(np.array([-3., 2., -1.]), np.ones(3))
        np.testing.assert_equal(positive, [0., 3., 0.])
        np.testing.assert_equal(negative, [2., 0., 0.])

    def test_opposite_redraws(self):
        p, c, w, u, d, a, b = examples()
        p[:, 0] = -12.
        a = np.ones((*p.shape, w.shape[-1]))
        b = np.zeros_like(a)
        b[1] = 3.
        dest = np.zeros((4, 4), int)
        dest[0, 2] = 1
        terms = (p, c, w, u, d, a, b, np.ones((3, 4)), -np.ones(4))
        args = ([(1, (dest, terms))], 5., 9., (1., .7, np.array([.2, .8])), np.ones(3))
        pos, neg, count = model.collect(*args, transform=model.magnitudes)[0, 1]
        linear, quadratic, _ = model.collect(*args)[0, 1]
        self.assertEqual(count, 2)
        self.assertGreater(pos+neg, abs(linear+quadratic))
        self.assertAlmostEqual(pos-neg, linear+quadratic)

    def test_report(self):
        out, pairs = io.StringIO(), io.StringIO()
        data = np.array([[[6, 2, 2], [2, 1, 1]], [[4, 1, 1], [9, 3, 3]]], float)
        model.report(out, pairs, data, range(2), terms=model.TERMS)
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual([r['term'] for r in rows], list(model.TERMS))
        self.assertEqual(float(rows[0]['gap']), 1.)
        self.assertIn('absolute_gap', pairs.getvalue())

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(paired_output_loss.TEST))
        self.assertEqual(len(model.TEST), 8192)
