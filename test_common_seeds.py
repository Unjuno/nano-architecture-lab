import csv
import io
import unittest

import numpy as np

import common_seeds as model
import equal_seeds


class CommonSeedsTest(unittest.TestCase):
    def test_filter_and_paired_draws(self):
        rows = np.zeros((5, 2, 5))
        rows[..., 1] = [[1, 0], [3, 1], [1, 2], [0, 2], [0, 0]]
        rows[..., 4] = [[90, 0], [9, 2], [2, 2], [0, 80], [0, 0]]
        out = io.StringIO()
        model.report(out, rows)
        strong, weak, gap = csv.DictReader(io.StringIO(out.getvalue()))
        self.assertEqual(strong['eligible_seeds'], '3')
        self.assertEqual(gap['common_seeds'], '2')
        self.assertEqual(strong['rows_in_common'], '4')
        self.assertEqual(weak['rows_in_common'], '3')
        self.assertEqual(float(strong['mean']), 2.5)
        self.assertEqual(float(weak['mean']), 1.5)
        for key in ('mean', 'lower', 'upper', 'leave_one_out_min', 'leave_one_out_max'):
            self.assertEqual(float(gap[key]), 1.)

    def test_one_pair_insufficient(self):
        rows = np.zeros((3, 2, 5))
        rows[0, :, 1] = 1
        with self.assertRaisesRegex(ValueError, 'common'):
            model.paired(rows)

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(equal_seeds.TEST))
        self.assertEqual(len(model.TEST), 4096)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None)
