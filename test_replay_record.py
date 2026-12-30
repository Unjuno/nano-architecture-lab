import unittest

from tools.verify_replay_record import RECORD, coverage, entries, verify


class ReplayRecordTest(unittest.TestCase):
    def test_archived_counts_and_titles(self):
        studies, files, cells = verify(RECORD.read_text())
        self.assertGreaterEqual(files, studies)
        self.assertGreater(cells, files)

    def test_duplicates_mismatched_numbers_and_bad_commits(self):
        text = RECORD.read_text()
        first = next(s for s in text.splitlines() if s.startswith('|['))
        heading = next(s for s in text.splitlines() if s.startswith('## ['))
        wrong_target = first.split('(experiments/')[0]+'(experiments/000.md)'+first.split('.md)')[1]
        for damaged in (first, heading+'\n'+wrong_target, heading+'\n'+first+'\n'+first,
                        heading.replace('/tree/', '/tree/0')+'\n'+first):
            with self.subTest(line=damaged):
                with self.assertRaises(ValueError):
                    entries(damaged)

    def test_publication_totals_exclude_earlier_and_later_replays(self):
        listed = {n: ('ref', 'title', (1, 20, 1000*n)) for n in (128, 129, 256, 257)}
        self.assertEqual(coverage(listed), 'このうち[実験129〜256](publication.md)は128件中 '
                                          '**2件**、CSV 2個、385,000セルです。')
        text = RECORD.read_text()
        self.assertEqual(text.splitlines().count(coverage(entries(text))), 1)

    def test_one_wrong_file_count_is_detected(self):
        text = RECORD.read_text()
        first = next(s for s in text.splitlines() if s.startswith('|['))
        amended = first.replace('.md)|', '.md)|99')
        with self.assertRaisesRegex(ValueError, 'ファイル数'):
            verify(text.replace(first, amended))
