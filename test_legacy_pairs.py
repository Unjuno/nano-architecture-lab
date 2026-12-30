"""Recheck the historical seed reductions and reject inconsistent archives."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools import verify_legacy_pairs as legacy


class LegacyPairsTest(unittest.TestCase):
    def test_coverage_and_archived_intervals(self):
        self.assertEqual(legacy.EXPERIMENTS, (*range(161, 197), 208, 241))
        self.assertEqual(sum(legacy.verify(n) for n in legacy.EXPERIMENTS), 239)
        with self.assertRaises(ValueError):
            legacy.verify(197)

    def test_inconsistent_transfer_rows(self):
        fields, rows = legacy.read(legacy.ROOT/'transfer_width_pairs.csv')
        values = np.array([[r[k] for k in fields[1:]] for r in rows], dtype=float)
        for col, error in [('one_affected', ValueError), ('zero_curvature', AssertionError),
                           ('one_minus_pre', AssertionError), ('own', AssertionError)]:
            edited = values.copy()
            edited[0, fields.index(col)-1] += 2
            with self.subTest(column=col), self.assertRaises(error):
                legacy.columns(241, fields[1:], edited, [])

    def test_weighted_bootstrap_retains_row_pairing(self):
        sample = np.array([[10., 1., 9.], [17., 9., 8.], [1., 0., 1.]])
        indices = np.random.default_rng(149).integers(3, size=(20000, 3))
        expected = sample[indices].sum(1)/3.
        np.testing.assert_array_equal(legacy.samples(sample, 149), expected)
        np.testing.assert_allclose(expected[:, 0]-expected[:, 1], expected[:, 2])

    def test_conditional_size_uses_pooled_means(self):
        a = np.array([[.1, .4, .2, .5], [.3, .2, .3, .0]])
        x = legacy.gains(a.mean(0))
        np.testing.assert_allclose(x, [[.2, .25, .8], [.3, .25, 1.2]])
        self.assertTrue(np.isnan(legacy.gains(a)[1, 1, 2]))

    def test_reject_edited_or_mislabeled_pairs(self):
        with TemporaryDirectory() as directory:
            tmp = Path(directory)/'pairs.csv'
            original = (legacy.ROOT/'row_win_pairs.csv').read_text().splitlines()
            with (legacy.ROOT/'row_win_pairs.csv').open() as stream:
                row = list(csv.reader(stream))[1]
            for error, body in [
                (ValueError, [original[0].replace('wins', 'lost'), *original[1:]]),
                (ValueError, [*original, original[-1]]),
                (ValueError, [original[0], ','.join([*row[:-1], 'nan']), *original[2:]]),
                (AssertionError, [original[0], ','.join([*row[:-1], '0.25']), *original[2:]]),
            ]:
                tmp.write_text('\n'.join(body)+'\n')
                with self.assertRaises(error):
                    legacy.compare(163, legacy.ROOT/'row_wins.csv', tmp, range(300400, 308592))

    def test_reject_edited_joint_limit(self):
        with TemporaryDirectory() as directory:
            tmp = Path(directory)/'summary.csv'
            fields, rows = legacy.read(legacy.ROOT/'midpoint_budget.csv')
            rows[1]['joint_upper'] = '0.5'
            with tmp.open('w', newline='') as f:
                writer = csv.DictWriter(f, fields)
                writer.writeheader()
                writer.writerows(rows)
            selected = legacy.ROOT/'midpoint_budget_pairs.csv'
            with self.assertRaises(AssertionError):
                legacy.compare(170, tmp, selected, legacy.ranges(legacy.ROOT/'midpoint_budget.py')['TEST'])
