"""Exercise the per-experiment runner without rerunning large simulations."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import catalog, reproduce as runner


class ReproduceTest(unittest.TestCase):
    def test_all_recipes_declare_inputs_and_outputs(self):
        seen = set()
        for page in catalog.pages():
            commands, outputs = runner.recipe(int(page.stem))
            referenced = {file for cmd in commands for file in
                          (*cmd.args, cmd.source, cmd.target) if file and file.endswith('.csv')}
            self.assertLessEqual(outputs, referenced)
            self.assertTrue(all((catalog.ROOT / name).is_file() for name in referenced))
            self.assertFalse(seen & outputs)
            seen.update(outputs)
        self.assertEqual(seen, {p.name for p in catalog.ROOT.glob('*.csv')})

    def test_multiple_outputs_and_redirects(self):
        commands, _ = runner.recipe(101)
        cmd, = commands
        self.assertIsNone(cmd.target)
        self.assertEqual(cmd.source, 'tail_scale.csv')
        self.assertEqual(cmd.args[-2:], ('layout_previous.csv', 'layout_cost.csv'))
        self.assertTrue(cmd.single_thread)
        cmd = runner.parse('python trial.py --holdout < a.csv > b.csv')
        self.assertEqual(cmd, runner.Command('trial.py', ('--holdout',), 'a.csv', 'b.csv', False))

    def test_rejects_unknown_recipes(self):
        with self.assertRaisesRegex(ValueError, '見つかりません'):
            runner.recipe(0)
        for text in ('python trial.py > ../a.csv', 'python trial.py > a.csv > b.csv',
                     'python trial.py | other', 'python ../trial.py', 'echo'):
            with self.assertRaises(ValueError, msg=text):
                runner.parse(text)

    def test_clean_work_directory_and_existing_destination(self):
        cmd = runner.parse('python fixture.py side.csv < source.csv > answer.csv')
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            (root / 'source.csv').write_text('sample,1\n')
            (root / 'answer.csv').write_text('sample,1\n')
            (root / 'side.csv').write_text('sample,2\n')
            (root / 'fixture.py').write_text(
                'import sys\nfrom pathlib import Path\n'
                'assert not Path(sys.argv[1]).exists()\n'
                'print(sys.stdin.read(), end="")\n'
                'Path(sys.argv[1]).write_text("sample,2\\n")\n')
            with (patch.object(runner, 'ROOT', root),
                  patch.object(runner, 'recipe', return_value=([cmd], {'answer.csv', 'side.csv'}))):
                self.assertTrue(runner.reproduce(1, root / 'copy'))
                self.assertEqual({p.name for p in (root / 'copy').iterdir()},
                                 {'answer.csv', 'side.csv'})
                with self.assertRaises(FileExistsError):
                    runner.reproduce(1, root / 'copy')
                (root / 'side.csv').write_text('sample,3\n')
                self.assertFalse(runner.reproduce(1))
                self.assertEqual((root / 'side.csv').read_text(), 'sample,3\n')

    def test_compare_csv_exact_cells(self):
        with TemporaryDirectory() as temp:
            a, b = Path(temp) / 'a', Path(temp) / 'b'
            a.write_bytes(b'"a,b",0\r\n')
            self.assertTrue(runner.first_difference(a, b))
            b.write_bytes(b'"a,b",0\n')
            self.assertIsNone(runner.first_difference(a, b))
            b.write_text('"a,b",1e-30\n')
            self.assertIn('1行2列', runner.first_difference(a, b))
            b.write_text('')
            self.assertIn('行数', runner.first_difference(a, b))
