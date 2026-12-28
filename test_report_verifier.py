"""Cross-check reported simultaneous intervals without the evaluation pipeline."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from contextlib import redirect_stdout
import io

import numpy as np

from seed_report import report
from tools.verify_seed_report import verify


class IntervalAuditTest(unittest.TestCase):
    def test_recalculation_and_corruption_detection(self):
        with TemporaryDirectory() as name, redirect_stdout(io.StringIO()):
            path = Path(name) / 'trial.csv'
            pairs = Path(name) / 'trial_pairs.csv'
            rng = np.random.default_rng(90)
            primary = {'one': rng.normal(size=22), 'two': np.full(22, .3)}
            with path.open('w') as out, pairs.open('w') as records:
                report(out, records, range(22), primary, {}, rng_seed=318)
            verify(path, 318)
            raw = pairs.read_text()
            pairs.write_text(raw.replace('\n1,', '\n0,'))
            with self.assertRaisesRegex(ValueError, 'seed'):
                verify(path, 318)
            pairs.write_text(raw.replace(str(primary['one'][1]), '300'))
            with self.assertRaises(AssertionError):
                verify(path, 318)
