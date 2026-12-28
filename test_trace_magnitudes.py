import csv
import io
import unittest

import numpy as np

import trace_magnitudes as model


class MagnitudeTest(unittest.TestCase):
    def test_minimum_and_counts_keep_draws_separate(self):
        data = np.ones((2, 1, 4, 4, 3))
        data[1, 0, 0, 2] = [1e-12, 0., .01]
        data[0, 0, 0, 2, 2] = 1e-13
        out = io.StringIO()
        model.report(csv.writer(out), 201, model.CASES[:1], data)
        rows = list(csv.reader(io.StringIO(out.getvalue())))
        self.assertEqual(len(rows), 16)
        self.assertEqual(rows[2], ['201', 'base', '1', 'correlated', '2', '4',
                                   '1e-12', '0.0', '1', '2'])
        data[0, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            model.report(csv.writer(out), 201, model.CASES[:1], data)

    def test_gate_settings_and_draws(self):
        data = model.trial([781, 712, 80], model.CASES)
        self.assertEqual(data.shape, (3, 4, 4, 4, 3))
        np.testing.assert_allclose(data[..., 0, 0], 1., atol=1e-14)
        self.assertTrue((data > 0).all())
        self.assertFalse(np.array_equal(data[..., 1], data[..., 2]))
