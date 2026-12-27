import csv
import io
import unittest

import numpy as np

import common_replication
import paired_sign as model


class SignTest(unittest.TestCase):
    def test_upper_tail_and_ties(self):
        self.assertEqual(model.sign_test([1., 1e-20, 0., -1., 2.]), (3, 1, 1, .75, 5/16))
        self.assertEqual(model.sign_test([-1, -2])[-1], 1.)
        self.assertEqual(model.sign_test([1]*5)[-1], 1/32)
        for gaps in ([0, 0], [], [np.nan], [[1]]):
            with self.assertRaises(ValueError):
                model.sign_test(gaps)

    def test_seed_counts_and_secondary_mean(self):
        rows = np.zeros((4, 2, 5))
        rows[..., 1] = [[3, 1], [1, 2], [1, 1], [1, 0]]
        rows[..., 4] = [[9, 2], [2, 4], [1, 3], [99, 0]]
        out = io.StringIO()
        model.summarize(out, rows)
        r = next(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual([int(r[k]) for k in ('common', 'positive', 'negative', 'ties')],
                         [3, 1, 1, 1])
        self.assertEqual(float(r['p_greater']), .75)
        self.assertAlmostEqual(float(r['mean_gap']), -1/3)

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(common_replication.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [(4096, None)], 5., high=9., policy=None,
                             thresholds=None, pairs_out=None)
