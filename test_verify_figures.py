"""Ensure every archived figure is covered and comparisons never modify the originals."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import verify_figures as figures


class VerifyFiguresTest(unittest.TestCase):
    def test_all_archived_pngs_have_recipes(self):
        expected = [name for group in figures.plots().values() for name in group]
        expected.append('replications.png')
        paths = [p for base in (figures.ROOT, figures.ROOT/'docs') for p in base.glob('*.png')]
        self.assertCountEqual([figures.published(name) for name in expected], paths)
        self.assertEqual(len(expected), len(set(expected)))

    def test_repeated_selection_and_multiple_images(self):
        generated = []

        def build(n, work, *, figures_only):
            self.assertTrue(figures_only)
            self.assertFalse(work.exists())
            generated.append(n)
            work.mkdir()
            for name in figures.plots()[n]:
                (work/name).write_bytes(figures.published(name).read_bytes())

        with patch.object(figures, 'reproduce', build), redirect_stdout(io.StringIO()):
            self.assertEqual(figures.verify([230, 6, 230]), 3)
            self.assertEqual(generated, [230, 6])
            with self.assertRaisesRegex(ValueError, '再生成する図'):
                figures.verify([230, -1])
            self.assertEqual(generated, [230, 6])

    def test_different_bytes_missing_and_ambiguous_paths(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'docs').mkdir()
            (root/'new').mkdir()
            result = root/'new'/'image.png'
            result.write_bytes(b'changed')
            with patch.object(figures, 'ROOT', root):
                with self.assertRaisesRegex(ValueError, '特定'):
                    figures.compare(result)
                reference = root/'docs'/result.name
                reference.write_bytes(b'original')
                with self.assertRaisesRegex(ValueError, 'バイト列'):
                    figures.compare(result)
                self.assertEqual(reference.read_bytes(), b'original')
                (root/result.name).write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, '特定'):
                    figures.compare(result)


if __name__ == '__main__':
    unittest.main()
