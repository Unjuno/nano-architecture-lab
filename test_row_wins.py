import csv
import io
import unittest

import paired_sign
import row_wins as model


class RowWinsTest(unittest.TestCase):
    def test_equal_seed_weight(self):
        groups = [([1], []), ([1], [2]), ([2, 3], [1, 2]), ([], [2])]
        out, pairs = io.StringIO(), io.StringIO()
        model.report(out, pairs, groups, range(10, 14))
        rows = list(csv.DictReader(io.StringIO(pairs.getvalue())))
        self.assertEqual([r['seed'] for r in rows], ['11', '12'])
        summary = next(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual([int(summary[k]) for k in ('wins', 'losses', 'ties')], [3, 1, 1])
        self.assertEqual(float(summary['mean']), .4375)
        self.assertEqual(float(summary['pooled_rate']), .7)
        self.assertEqual(float(summary['upper']), .875)

    def test_all_ties_and_missing(self):
        self.assertEqual(next(model.comparisons([([2], [2, 2])], [4]))[-1], .5)
        with self.assertRaisesRegex(ValueError, 'common'):
            model.report(None, None, [([], [1])], [4])

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(paired_sign.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
