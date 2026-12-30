"""Trace each numerical comparison in the reader's guide to the exact CSV record."""
import csv
from pathlib import Path
import re
import unittest

from tools.reproduce import recipe


ROOT = Path(__file__).resolve().parent
GUIDE = ROOT/'docs'/'findings.md'


class FindingsTest(unittest.TestCase):
    def test_displayed_intervals_and_sources(self):
        lines = [line for line in GUIDE.read_text().splitlines() if line.startswith('|[')]
        names = []
        for line in lines:
            with self.subTest(line=line):
                ref, caption, mean, interval, family, link = line.strip('|').split('|')
                n = int(re.fullmatch(r'\[(\d+)\]\(experiments/\1\.md\)', ref)[1])
                row, table = re.fullmatch(r'\[(\d+)行\]\(\.\./([a-z0-9_]+\.csv)\)', link).groups()
                self.assertIn(table, recipe(n)[1])
                self.assertGreaterEqual(int(row), 2)
                with (ROOT/table).open() as stream:
                    data = list(csv.DictReader(stream))[int(row)-2]
                self.assertIn(' − ', caption)
                names.append((n, data.get('pattern', ''), data['metric']))
                self.assertEqual(family, '個別' if n == 196 or (n in (208, 241)
                                  and data['scope'] == 'primary') else '同時')
                prefix = 'joint_' if family == '同時' and n not in (208, 241) else ''
                factor = 1.e9 if n in (129, 141, 196, 208, 241) else 1.

                def shown(field):
                    digits = 9 if n == 256 else 6
                    return f'{float(data[field])*factor:+.{digits}f}'.replace('-', '−')

                self.assertEqual(mean, shown('mean'))
                self.assertEqual(interval, '['+shown(prefix+'lower')+', '+shown(prefix+'upper')+']')
        self.assertEqual(names, [
            (198, '', 'state_minus_path'), (198, '', 'lag1_state_minus_path'),
            *((216, '', f'base sigma=0.03 {name}_minus_Q') for name in 'EFS'),
            *((219, '', f'{label} beta=0.5 sigma=0.03 Q_minus_B16') for label in ('pulse', 'smooth')),
            *((233, '', f'a=0.93 r=-0.6 lag={lag} joint M_minus_L') for lag in (1, 128)),
            *((246, '', f'p=256 beta=0.5 sigma=0.03 loss_{name}') for name in ('K_minus_E', 'E_minus_R')),
            (247, '', 'p=256 low loss_E_minus_B'), (247, '', 'p=256 fall loss_E_minus_B'),
            (247, '', 'p=256 fall loss_K_minus_B'),
            *((253, '', f'a=0.93 r=-0.6 w=1.00 T_minus_{name}') for name in 'JR'),
            *((254, '', f'a=0.93 r=+0.6 sigma=1.00 {group} B_minus_U') for group in 'HP'),
            *((256, '', f'a=0.93 r=-0.6 sigma=0.50 {pair}_adjusted') for pair in 'CX'),
            (129, 'step', 'slope_vs_shared'), (141, 'step', 'vs_129'), (196, '', 'own_minus_swap'),
            (208, '', 'both_gap'), (208, '', 'one_gap'), (241, '', 'one_gap'),
        ])

    def test_timed_mean_and_scope(self):
        text = GUIDE.read_text()
        with (ROOT/'timed_compare.csv').open() as stream:
            means = {row['metric']: float(row['mean']) for row in csv.DictReader(stream)
                     if row['scope'] == 'base sigma=0.03 lag=all'}
        self.assertIn(f"{means['E']:.6f} から {means['Q']:.6f}", text)
        self.assertIn('この表だけ平均差と区間を10⁹倍', text)
        self.assertIn('単一ヘッドの合成系列', text)


if __name__ == '__main__':
    unittest.main()
