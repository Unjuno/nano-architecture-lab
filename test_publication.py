"""Publication checks run on a source tree even when the Git history is absent."""
from collections import defaultdict
import re
import unittest

from tools.verify_publication import (NUMBERS, PAGE, ROOT, Revision, check_files, history, plan_path,
                                      recipe, record, version)


class PublicationTest(unittest.TestCase):
    def test_documented_studies_and_tables(self):
        seen = set()
        products = set()
        for line in PAGE.read_text().splitlines():
            if not line.startswith('|['):
                continue
            title, earlier, result, count = line.strip('|').split('|')
            n = int(title[1:4])
            self.assertIn(n, NUMBERS)
            self.assertNotIn(n, seen)
            seen.add(n)
            path = f'experiments/{n}.md'
            label = (ROOT/'docs'/path).read_text().splitlines()[0].removeprefix('# ')
            self.assertEqual(title, f'[{label}]({path})')
            tables = recipe(n)[1]
            self.assertEqual(len(tables), int(count))
            self.assertFalse(tables & products)
            products.update(tables)
            for entry, target in [(result, None), *((p, plan_path(n) if n >= 196 else None)
                                                   for p in earlier.split(' → '))]:
                sha, = re.findall(r'/([a-f0-9]{40})[)/]', entry)
                self.assertEqual(version(Revision(1, sha, ''), target), entry)
        self.assertEqual(seen, set(NUMBERS))
        self.assertIn(f'{len(seen)}件の結果ページと出力CSV {len(products)}個', PAGE.read_text())

    def test_readers_can_find_the_publication_history(self):
        self.assertIn('](docs/publication.md)', (ROOT/'README.md').read_text())
        self.assertIn('](publication.md)', (ROOT/'docs'/'reproduce.md').read_text())

    def test_history_order_and_deletion(self):
        a, b, c, zero = [x*40 for x in 'abc0']
        log = (f'@{a}\n\n:000000 100644 {zero} {b} A\tA.csv\n'
               f'@{b}\n:100644 100644 {b} {c} M\tA.csv\n'
               f':000000 100644 {zero} {c} A\tB.csv\n'
               f'@{c}\n:100644 000000 {c} {zero} D\tB.csv\n')
        changes = history(log)
        self.assertEqual(changes['A.csv'], [Revision(1, a, b), Revision(2, b, c)])
        check_files(changes, {'A.csv'}, [c])
        for path, value in [('A.csv', b), ('B.csv', c), ('C.csv', c)]:
            with self.assertRaises(ValueError):
                check_files(changes, {path}, [value])
        with self.assertRaises(ValueError):
            history('@broken\n')

    def test_results_cannot_supply_their_own_plan(self):
        self.assertEqual(plan_path(198), 'docs/experiments/197.md')
        self.assertEqual(plan_path(196), 'docs/protocols/196.md')
        plan = Revision(1, '1'*40, 'a'*40)
        release = Revision(2, '2'*40, 'b'*40)
        change = Revision(3, '3'*40, 'c'*40)
        state = defaultdict(list)
        cmds, products = recipe(196)
        for cmd in cmds:
            state[cmd.script] = [plan]
        for path in [*products, 'docs/experiments/196.md']:
            state[path] = [release]
        state[plan_path(196)] = [release]
        with self.assertRaisesRegex(ValueError, '結果より前'):
            record(196, state, set())
        state[plan_path(196)] = [plan, release]
        paths = set()
        self.assertEqual(record(196, state, paths), (release, release, [plan], 3))
        self.assertTrue(products <= paths)
        self.assertIn('tools/verify_paired_width.py', paths)
        state['paired_width.csv'].append(change)
        with self.assertRaisesRegex(ValueError, '初出時'):
            record(196, state, set())
        state['paired_width.csv'] = [change]
        with self.assertRaisesRegex(ValueError, '同時'):
            record(196, state, set())


if __name__ == '__main__':
    unittest.main()
