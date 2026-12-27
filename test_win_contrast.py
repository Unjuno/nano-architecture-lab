import csv
import io
import unittest

import row_wins
import win_contrast as model


class WinContrastTest(unittest.TestCase):
    def test_ties_and_equal_seed_weight(self):
        groups = [([], [2]), ([1, 3], [2]), ([1, 3], [1]), ([1], [2])]
        out, pairs = io.StringIO(), io.StringIO()
        model.report(out, pairs, groups, range(20, 24))
        records = list(csv.DictReader(io.StringIO(pairs.getvalue())))
        self.assertEqual([r['seed'] for r in records], ['22', '23'])
        self.assertEqual(records[0]['row_ties'], '1')
        summary = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual([float(r['mean']) for r in summary], [.5, .375, .125])
        self.assertEqual([summary[2][k] for k in ('common', 'mean_ties', 'used')], ['3','1','2'])

    def test_paired_sampling(self):
        groups = [([3], [1]), ([1], [2]), ([3, 4], [2, 1])]
        out = io.StringIO()
        model.report(out, io.StringIO(), groups, range(3))
        gap = list(csv.DictReader(io.StringIO(out.getvalue())))[2]
        self.assertEqual([float(gap[k]) for k in ('mean', 'lower', 'upper')], [0., 0., 0.])
        with self.assertRaisesRegex(ValueError, 'unequal'):
            model.report(out, io.StringIO(), [([1], [1])], [0])

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(row_wins.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
