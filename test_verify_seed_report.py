from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from seed_report import report
from tools.verify_seed_report import resampled_means, verify


class VerifySeedReportTest(unittest.TestCase):
    def test_frequency_weighting_matches_repeated_indices(self):
        rng = np.random.default_rng(203)
        for n, k in ((5, 2), (103, 52), (400, 80)):
            data = rng.normal(size=(n, k))
            ids = rng.choice(n, size=(13, n))
            ids[0] = 0
            ids[1] = np.arange(n)[::-1]
            actual = resampled_means(data, ids)
            np.testing.assert_allclose(actual, data[ids].mean(1), atol=1e-13, rtol=0.)

    def test_verify_constant_column_and_correlated_metrics(self):
        x = np.random.default_rng(198).normal(size=15)
        primary = {'x': x, 'twice': 2*x, 'fixed': np.full(len(x), .2)}
        with TemporaryDirectory() as folder:
            path = Path(folder)/'results.csv'
            with path.open('w') as out, (Path(folder)/'results_pairs.csv').open('w') as pairs:
                report(out, pairs, range(len(x)), primary, {}, rng_seed=437)
            verify(path, 437)
            path.write_text(path.read_text().replace('primary,x,15,', 'primary,x,17,'))
            with self.assertRaisesRegex(ValueError, 'seed counts'):
                verify(path, 437)

    def test_catalogued_reports_and_legacy_layout(self):
        from tools.verify_seed_report import marked_reports, read_pairs
        numbers = [197, 198, 219]
        reports = marked_reports(numbers)
        self.assertEqual([n for n, _, _ in reports], numbers)
        for (_, path, seeds), count in zip(reports, (2, 4, 104), strict=True):
            primary, sample = read_pairs(path, seeds)
            self.assertEqual(len(primary), count)
            self.assertEqual(sample.shape, (len(seeds), count))
        self.assertEqual(reports[-1][2].step, 32)
        with self.assertRaises(ValueError):
            marked_reports([208])
        with self.assertRaises(ValueError):
            marked_reports([198, 198])

    def test_duplicate_columns_truncated_intervals_and_changed_seeds(self):
        from tools.verify_seed_report import read_pairs
        with TemporaryDirectory() as folder:
            path = Path(folder)/'summary.csv'
            paired = Path(folder)/'summary_pairs.csv'
            with path.open('w') as out, paired.open('w') as pairs:
                report(out, pairs, range(11, 14), {'x': [1., 2., 3.]}, {}, rng_seed=198)
            raw = paired.read_text()
            lines = path.read_text().splitlines()
            with self.assertRaisesRegex(ValueError, 'seed sequence'):
                read_pairs(path, range(12, 15))
            for malformed in (raw.replace('seed,x', 'seed,x,x'), raw.replace('12,2.0', '12,2.0,4.0'),
                              raw.replace('12,2.0', '12,nan')):
                paired.write_text(malformed)
                with self.assertRaises(ValueError):
                    read_pairs(path)
            paired.write_text(raw)
            for malformed in (lines+[lines[-1]], [lines[0], lines[1].rsplit(',', 1)[0]+',']):
                path.write_text('\n'.join(malformed)+'\n')
                with self.assertRaises(ValueError):
                    read_pairs(path)
