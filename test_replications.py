"""Check the data and statistical statements in the independent-repeat figure."""
import unittest

from tools import plot_replications as figure


class ReplicationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(figure.estimates())

    def test_five_repeat_intervals_cover_zero(self):
        self.assertEqual(len(self.rows), 10)
        for first, repeat in zip(self.rows[::2], self.rows[1::2], strict=True):
            self.assertEqual(first[:2], repeat[:2])
            self.assertEqual(repeat[2], first[2]+1)
            self.assertLess(repeat[-2], 0)
            self.assertGreater(repeat[-1], 0)

    def test_published_table_matches_seed_data(self):
        self.assertEqual(figure.notes(self.rows), (figure.DOCS / 'replications.md').read_text())
        self.assertTrue((figure.DOCS / 'replications.png').is_file())
