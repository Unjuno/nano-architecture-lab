import csv
import io
import unittest

import numpy as np

import absolute_output_loss
import output_improvement as model


class ImprovementTest(unittest.TestCase):
    def test_net_change(self):
        gain, improved = model.improvement(np.array([-2., -1., 1.]), np.ones(3))
        np.testing.assert_equal(gain, [1., 0., 0.])
        np.testing.assert_equal(improved, [True, False, False])

    def test_seed_weighting_and_zero_frequency(self):
        data = np.array([[[6, 2, 3], [0, 0, 1]], [[0, 0, 1], [0, 0, 2]],
                         [[90, 1, 1], [0, 0, 0]]], float)
        out, pairs = io.StringIO(), io.StringIO()
        model.report(out, pairs, data, range(3))
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        np.testing.assert_allclose([float(r['strong']) for r in rows], [1., 1/3, 3.])
        self.assertEqual(rows[0]['valid_draws'], '20000')
        self.assertEqual(rows[2]['valid_draws'], '0')
        self.assertEqual(len(list(csv.DictReader(io.StringIO(pairs.getvalue())))), 2)

    def test_paired_draws(self):
        data = np.array([[[2, 1, 1], [1, 1, 1]], [[8, 1, 2], [9, 2, 3]]], float)
        out = io.StringIO()
        model.report(out, io.StringIO(), data, range(2))
        r = next(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual([float(r[k]) for k in ('gap','lower','upper')], [1., 1., 1.])

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(absolute_output_loss.TEST))
        self.assertEqual(len(model.TEST), 8192)
