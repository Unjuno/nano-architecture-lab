from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools import seed_audit as audit


class SeedAuditTest(unittest.TestCase):
    def test_report_tracks_published_experiments(self):
        entries = audit.audit()
        self.assertEqual(audit.render(entries), audit.REPORT.read_text())
        by_number = {e.number: e for e in entries}
        self.assertEqual(by_number[129].test, range(140900, 144996))
        self.assertEqual(by_number[132].calibration, {'TRAIN': range(153800, 154824)})
        self.assertEqual(by_number[196].count, 739)
        self.assertEqual(by_number[211].calibration, {'TUNE': range(839400, 843496)})
        self.assertEqual(by_number[212].calibration, {'REFERENCE': range(860400, 864496)})

    def test_touching_ranges_valid_and_overlapping_ranges_invalid(self):
        a = audit.Entry(1, 'a.py', range(5, 8), {'TRAIN': range(1, 5)}, None, 0)
        b = audit.Entry(2, 'b.py', range(8, 10), {}, None, 0)
        audit.check_ranges([b, a])
        for overlap in [range(2, 3), range(4, 6), range(7, 8), range(1, 11)]:
            with self.assertRaises(ValueError):
                audit.check_ranges([a, audit.Entry(2, 'b.py', overlap, {}, None, 0)])

    def test_rejects_ambiguous_range(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'test.py'
            for source in ('TEST = range(1, 1)', 'TEST = range(10, 20, 2)',
                           'TEST = range(1, 2)\nTEST = range(2, 3)', 'TUNE = range(1, stop)'):
                path.write_text(source)
                with self.assertRaises(ValueError):
                    audit.ranges(path)
            path.write_text('from other import TEST as TRAIN\nTEST = range(5, 10)')
            self.assertEqual(audit.ranges(path), {'TEST': range(5, 10)})

    def test_selected_or_whole_blocks_are_explicit(self):
        with TemporaryDirectory() as tmp:
            paired, summary = [Path(tmp) / name for name in ('pairs.csv', 'result.csv')]
            paired.write_text('seed,x\n2,a\n6,b\n')
            test = range(2, 10)
            summary.write_text('seeds,common\n8,2\n')
            self.assertEqual(audit.check_pairs(paired, summary, test, selected=True), 2)
            with self.assertRaises(ValueError):
                audit.check_pairs(paired, summary, test)
            summary.write_text('seeds\n2\n')
            self.assertEqual(audit.check_pairs(paired, summary, test, block=4), 2)
            for ids in ((2, 2), (6, 2), (2, 5), (2,), (2, 10)):
                paired.write_text('seed,x\n'+''.join(f'{s},a\n' for s in ids))
                with self.assertRaises(ValueError):
                    audit.check_pairs(paired, summary, test, block=4)
            paired.write_text('seed,x\n2,a\n6,b\n')
            summary.write_text('seeds\n2\n4\n')
            with self.assertRaises(ValueError):
                audit.check_pairs(paired, summary, test, block=4)
