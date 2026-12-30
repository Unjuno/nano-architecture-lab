"""Numerical checks for the early output pathway and its research guide."""
import csv
import unittest

from tools import verify_output_summaries as audit
from tools.seed_audit import ranges

# Each entry selects one row of the original publication. Early entries use
# simultaneous intervals. Experiment 208 has a separate family for its secondary test.
SELECTION = [
    (129, 'step', 'slope_vs_shared'), (129, 'pulse', 'slope_vs_shared'),
    (140, 'step', 'vs_129'), (140, 'pulse', 'vs_129'),
    (140, 'step', 'vs_138'), (140, 'pulse', 'vs_138'),
    (141, 'step', 'vs_129'), (141, 'pulse', 'vs_129'),
    (141, 'step', 'vs_138'), (141, 'pulse', 'vs_138'),
    (142, 'pulse', 'vs_direction'), (142, 'pulse', 'vs_within'),
    (147, 'pulse', 'b3_vs_increase'), (147, 'pulse', 'b3_vs_decrease'),
    (149, '', 'strong_minus_weak'), (150, '', 'quadratic_strong_minus_weak'),
    (151, '', 'quadratic_strong_minus_weak'), (151, '', 'linear_strong_minus_weak'),
    (151, '', 'total_strong_minus_weak'),
    (156, '', 'coefficient_gap'), (157, '', 'equal_gap'), (158, '', 'seed_gap'),
    (159, '', 'paired_gap'), (160, '', 'common_gap'), (161, '', 'paired_gap'),
    (165, '', 'total'), (168, '', 'gate_minus_random'), (172, '', 'rank_minus_shuffle'),
    (173, '', 'reverse_minus_shuffle'), (176, '', 'joint_minus_shuffle'),
    (177, '', 'optimal_minus_shuffle'), (187, '', 'skip_minus_fixed'),
    (192, '', 'continuous_minus_skip'), (193, '', 'continuous_minus_skip'),
    (195, '', 'predicted_slope'), (195, '', 'actual_slope'), (196, '', 'own_minus_swap'),
    (208, '', 'both_gap'), (208, '', 'one_gap'), (241, '', 'one_gap'),
]


def expected(n, pattern, metric):
    command = audit.recipe(n)[0][0]
    with (audit.ROOT / command.target).open(newline='') as stream:
        row, = (r for r in csv.DictReader(stream) if r.get('pattern', '') == pattern
                and r.get('metric', r.get('term')) == metric)
    seeds = len(ranges(audit.ROOT / command.script)['TEST'])
    common = row.get('common', row.get('common_seeds'))
    if n == 160:
        common = audit.read(160)['common_strong']['seeds']
    count = f'{seeds:,}' if common is None else f'{int(common):,} / {seeds:,}'
    factor = 1e6 if 156 <= n <= 161 else 1e9
    prefix = 'joint_' if pattern else ''
    digits = 5 if pattern else 3
    values = [f'{factor * float(row[k]):+.{digits}f}'.replace('-', '−')
              for k in ('gap' if n == 165 else 'mean', prefix + 'lower', prefix + 'upper')]
    return [f'[{n}](experiments/{n}.md)', count, values[0],
            f'[{values[1]}, {values[2]}]', f'[CSV](../{command.target})']


class OutputSummaryTest(unittest.TestCase):
    def test_archive(self):
        self.assertEqual(audit.verify(), (1431, 85))

    def test_damage_to_quarter(self):
        table = audit.read(129)
        table['pulse', 'slope_vs_shared']['quarter_2'] += 1e-11
        with self.assertRaises(ValueError):
            audit.check_patterns(129, table)

    def test_missing_and_shifted_joint_limits(self):
        for change in ('move', 'remove'):
            table = audit.read(142)
            row = table['pulse', 'vs_within']
            if change == 'move':
                row['joint_lower'] *= 1.01
                row['joint_upper'] *= 1.01
            else:
                del row['joint_lower'], row['joint_upper']
            with self.assertRaises(ValueError):
                audit.check_patterns(142, table)

    def test_group_denominators(self):
        table = audit.read(153)
        table['strong']['mass'] *= 2
        with self.assertRaises(ValueError):
            audit.check_groups(153, table)

    def test_group_interaction(self):
        table = audit.read(160)
        table['eligible_minus_common_gap']['mean'] *= -1
        with self.assertRaises(ValueError):
            audit.check_groups(160, table)

    def test_guide(self):
        guide = (audit.ROOT / 'docs' / 'output_results.md').read_text()
        rows = [line.strip('|').split('|') for line in guide.splitlines() if line.startswith('|[')]
        self.assertEqual(len(rows), len(SELECTION))
        for row, key in zip(rows, SELECTION, strict=True):
            with self.subTest(key=key):
                self.assertEqual([row[0], *row[2:]], expected(*key))


if __name__ == '__main__':
    unittest.main()
