import csv
import io
import unittest

import numpy as np

import common_replication as model
import seed_selection


class ReplicationTest(unittest.TestCase):
    def test_seed_identity_and_gap(self):
        rows = np.zeros((5, 2, 5))
        rows[..., 1] = [[1, 0], [3, 1], [0, 0], [0, 2], [1, 2]]
        rows[..., 4] = [[90, 0], [9, 2], [0, 0], [0, 80], [2, 6]]
        pairs, out = io.StringIO(), io.StringIO()
        model.write_pairs(pairs, rows, range(100, 105))
        model.report(out, rows)
        records = list(csv.DictReader(io.StringIO(pairs.getvalue())))
        self.assertEqual([r['seed'] for r in records], ['101', '104'])
        self.assertEqual([r['strong_rows'] for r in records], ['3', '1'])
        self.assertEqual([float(r['paired_gap']) for r in records], [1., -1.])
        for metric in csv.DictReader(io.StringIO(out.getvalue())):
            values = [float(r[metric['metric']]) for r in records]
            self.assertEqual(np.mean(values), float(metric['mean']))
        with self.assertRaises(ValueError):
            model.write_pairs(io.StringIO(), rows, range(4))

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(seed_selection.TEST))
        self.assertEqual(len(model.TEST), 8192)
        for size in (4096, 8191, 8193):
            with self.assertRaisesRegex(ValueError, '8192'):
                model.experiment(None, [(size, None)], 5., high=9., policy=None,
                                 thresholds=None, pairs_out=None)
