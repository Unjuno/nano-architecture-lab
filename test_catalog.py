"""Keep the published notes, commands and checked-in result tables connected."""
import re
import unittest

from tools import catalog


class CatalogTest(unittest.TestCase):
    def test_index_matches_notes(self):
        self.assertEqual((catalog.NOTES / 'README.md').read_text(), catalog.render())

    def test_local_links(self):
        for path in [catalog.ROOT / 'README.md', *(catalog.ROOT / 'docs').rglob('*.md')]:
            for target in re.findall(r'\]\(([^)]+)\)', path.read_text()):
                if target.startswith(('https://', 'http://', '#')):
                    continue
                local = path.parent / target.partition('#')[0]
                self.assertTrue(local.is_file(), f'{path.name} links to missing {target}')

    def test_results_and_commands(self):
        outputs = set()
        commands = []
        for path in catalog.pages():
            section = path.read_text().split('\n## 再現\n')[1]
            outputs.update(re.findall(r'\]\(\.\./\.\./([^/]+\.csv)\)', section))
            commands.extend(section.split('```sh\n')[1].split('\n```')[0].splitlines())
        recipe = (catalog.NOTES.parent / 'reproduce.md').read_text().split('## 全実験のコマンド')[1]
        expected = [cmd for cmd in recipe.splitlines() if 'python ' in cmd and '.py' in cmd]
        # Simulations are in experiment order. Legacy standalone plots come last.
        simulations = [line for line in commands if not line.startswith('python plot_')]
        self.assertEqual(simulations, expected[:len(simulations)])
        self.assertCountEqual(commands, expected)
        self.assertEqual(outputs, {path.name for path in catalog.ROOT.glob('*.csv')})
