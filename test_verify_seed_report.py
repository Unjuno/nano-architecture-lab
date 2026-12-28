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
