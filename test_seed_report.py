import csv
import io
import unittest

import numpy as np

from seed_report import report


class SeedReportTest(unittest.TestCase):
    def test_distinct_seeds_and_complete_rows(self):
        for seeds, primary in [([1, 1], {'loss': [2., 1.]}), ([1, 2], {}),
                               ([1, 2], {'bad': [1.]}), ([1, 2], {'bad': [1., np.inf]})]:
            with self.assertRaises(ValueError):
                report(io.StringIO(), io.StringIO(), seeds, primary, {}, rng_seed=5)

    def test_only_primary_get_intervals(self):
        out, pairs = io.StringIO(), io.StringIO()
        primary = {'a': np.arange(12)*.2, 'b': np.ones(12)}
        report(out, pairs, range(12), primary, {('1', 'age'): np.arange(12)}, rng_seed=27)
        out.seek(0)
        pairs.seek(0)
        table = list(csv.DictReader(out))
        rows = list(csv.DictReader(pairs))
        self.assertEqual(len(rows), 12)
        self.assertEqual(list(rows[0]), ['seed', 'a', 'b'])
        self.assertEqual(len(table), 3)
        self.assertLess(float(table[0]['joint_lower']), float(table[0]['mean']))
        self.assertEqual(float(table[1]['joint_upper']), 1.)
        self.assertEqual(table[2]['joint_lower'], '')
        self.assertEqual(table[2]['scope'], '1')

    def test_counting_preserves_seed_records_and_contrasts(self):
        x = np.random.default_rng(44).normal(size=(31, 8))
        primary = {str(i): column for i, column in enumerate(x.T)}

        def output(flag):
            out, pairs = io.StringIO(), io.StringIO()
            report(out, pairs, range(len(x)), primary, {}, rng_seed=122, count_repeats=flag)
            out.seek(0)
            numbers = [[float(v) for v in row[3:]] for row in list(csv.reader(out))[1:]]
            return pairs.getvalue(), numbers

        direct, counted = output(False), output(True)
        self.assertEqual(direct[0], counted[0])
        np.testing.assert_allclose(direct[1], counted[1], rtol=1e-12, atol=1e-14)
