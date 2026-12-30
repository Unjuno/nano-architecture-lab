"""Check displayed table entries and interval endpoints against published numbers."""
import csv
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parent
CASES = ('base', 'decay', 'write', 'both')
LABELS = ('0.995 / 0.5', '0.980 / 0.5', '0.995 / 1', '0.980 / 1')


def read_tables(number, filename):
    note = (ROOT / 'docs' / 'experiments' / f'{number}.md').read_text()
    entries = [s.strip('|').split('|') for s in note.splitlines() if s.startswith('|0.')]
    with (ROOT / filename).open() as handle:
        archive = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}
    return entries, archive


class ReportTablesTest(unittest.TestCase):
    def check_interval(self, text, record):
        printed = re.findall(r'[+-]?\d+\.\d+', text.replace('−', '-'))
        expected = [float(f"{float(record[k]):.6f}") for k in ('mean', 'joint_lower', 'joint_upper')]
        self.assertEqual([float(x) for x in printed], expected)

    def test_energy_gate(self):
        entries, archive = read_tables(207, 'energy_gate.csv')
        self.assertEqual(len(entries), 12)
        for i, name in enumerate(CASES):
            losses, effects, controls = entries[i::4]
            for row in (losses, effects, controls):
                self.assertEqual(row[0], LABELS[i])

            def mean(key):
                return float(archive[name+' lag=all', key]['mean'])

            keys = ('R_matched', 'R_unscaled', 'R_capped', 'R_gated', 'R_swap', 'state', 'linear')
            self.assertEqual(losses[1:], [f'{mean(k):.6f}' for k in keys])
            self.assertEqual(effects[2:], [f'{mean("R_raw_limit"):.1%}', f'{mean("R_gate"):.4f}'])
            for cell, key in [(effects[1], 'gated_minus_capped_R'),
                              (controls[1], 'matched_minus_gated_R'),
                              (controls[2], 'swap_minus_gated_R')]:
                self.check_interval(cell, archive['primary', name+'_'+key])

    def test_projection_limit(self):
        entries, archive = read_tables(209, 'projection_limit.csv')
        self.assertEqual(len(entries), 16)
        for i in range(8):
            sigma = '0.03' if i < 4 else '0.30'
            cell = CASES[i % 4]+' sigma='+sigma
            loss, swap = entries[i::8]
            for row in (loss, swap):
                self.assertEqual(row[:2], [sigma, LABELS[i % 4]])

            def mean(key):
                return float(archive[cell+' lag=all', key]['mean'])

            def primary(key):
                return archive['primary', cell+' '+key]

            fields = ('given', 'scalar', 'linear')
            self.assertEqual(loss[2:5], [f'{mean(k):.6f}' for k in fields])
            scale, direction = [float(primary(k)['mean']) for k in
                                ('given_minus_scalar', 'scalar_minus_linear')]
            ratio = direction/float(primary('given_minus_linear')['mean'])
            self.assertEqual(loss[5:], [f'{scale:.6f}', f'{direction:.6f}', f'{ratio:.1%}'])
            self.assertEqual(swap[2], f'{mean("empirical"):.6f}')
            self.check_interval(swap[3], primary('gated_minus_empirical'))
            self.check_interval(swap[4], primary('swap_minus_empirical'))

    def test_route_trace(self):
        _, archive = read_tables(210, 'route_trace.csv')
        note = (ROOT / 'docs' / 'experiments' / '210.md').read_text()
        entries = [s.strip('|').split('|') for s in note.splitlines() if s.startswith('|')]
        for i, beta in enumerate(('0.5', '1.0')):
            losses, timeline = [row[1:] for row in entries if row[0] == beta]

            def mean(key, lag='all'):
                return float(archive[f'beta={beta} lag={lag}', key]['mean'])

            keys = ('write', 'predicted', 'key_rule', 'sign_rule', 'swap')
            self.assertEqual(losses, [f'{mean(k):.6f}' for k in keys])
            gaps = [mean('write', t)-mean('sign_rule', t) for t in (1, 8, 32, 128)]
            self.assertEqual(timeline, [f'{d:+.6f}'.replace('-', '−') for d in gaps])
            intervals = [r for r in entries if ' − ' in r[0]]
            self.assertEqual(len(intervals), 6)
            for row in intervals:
                metric = row[0].replace(' − ', '_minus_')
                self.check_interval(row[1+i], archive['primary', f'beta={beta} {metric}'])

    def check_panels(self, number, filename, fields, contrasts, timeline):
        entries, archive = read_tables(number, filename)
        self.assertEqual(len(entries), 8*(len(contrasts)+2))
        for i in range(8):
            sigma = '0.03' if i < 4 else '0.30'
            label = CASES[i % 4]+' sigma='+sigma
            scores, *effects, history = entries[i::8]
            for row in (scores, *effects, history):
                self.assertEqual(row[:2], [sigma, LABELS[i % 4]])

            def mean(key, lag='all'):
                return float(archive[f'{label} lag={lag}', key]['mean'])

            self.assertEqual(scores[2:], [f'{mean(k):.6f}' for k in fields])
            for row, keys in zip(effects, contrasts, strict=True):
                for value, key in zip(row[2:], keys, strict=True):
                    self.check_interval(value, archive['primary', label+' '+key])
            left, right = timeline
            gaps = [mean(left, t)-mean(right, t) for t in (1, 8, 32, 128)]
            self.assertEqual(history[2:], [f'{d:+.6f}'.replace('-', '−') for d in gaps])

    def test_length_exchange(self):
        self.check_panels(212, 'length_exchange.csv', 'EARXFP',
                          [('X_minus_E', 'numerator_minus_denominator'),
                           ('numerator', 'denominator'), ('E_minus_F', 'E_minus_P', 'F_minus_P')],
                          'EF')
        from tools.plot_readout import values
        data = values(ROOT / 'length_exchange.csv', [('numerator', -1), ('denominator', -1),
                                                      ('E_minus_F', 1)])
        self.assertEqual(data.shape, (3, 8, 3))

    def test_tilt_compare(self):
        self.check_panels(211, 'tilt_compare.csv', 'ETXVNMC',
                          [('E_minus_T', 'X_minus_T', 'V_minus_T'), ('N_minus_T', 'T_minus_C'),
                           ('T_minus_M', 'E_minus_M')], 'ET')
        from tools.plot_readout import values
        data = values(ROOT / 'tilt_compare.csv', [('E_minus_T', 1), ('X_minus_T', 1),
                                                   ('V_minus_T', 1)])
        self.assertEqual(data.shape, (3, 8, 3))

    def test_route_timing(self):
        _, archive = read_tables(213, 'route_timing.csv')
        note = (ROOT / 'docs' / 'experiments' / '213.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines() if s.startswith('|')]
        numeric = [r for r in rows if r[0] in ('0.5', '1.0')]
        self.assertEqual(len(numeric), 16)
        seen = set()

        def check(cell, key):
            self.check_interval(cell, archive['primary', key])
            seen.add(key)

        for b in ('0.5', '1.0'):
            immediate, = [r for r in numeric if len(r) == 2 and r[0] == b]
            check(immediate[1], f'b={b} first_F_minus_T')
            for c in ('0.5', '1.0'):
                name = f'b={b} c={c}'
                scores, effects, *other, delayed = [r[2:] for r in numeric if r[:2] == [b, c]]
                self.assertEqual(scores, [f"{float(archive[name+' lag=all', k]['mean']):.6f}"
                                          for k in 'FRTJ'])
                for cell, field in zip(effects, ('F_minus_T', 'R_minus_T'), strict=True):
                    check(cell, name+' '+field)
                if b == '1.0':
                    extra, = other
                    for cell, field in zip(extra, ('F_minus_J', 'T_minus_J', 'R_minus_J'), strict=True):
                        check(cell, name+' '+field)
                else:
                    self.assertFalse(other)
                check(delayed[0], name+' late_F_minus_T')
        for row, field in zip(rows[-3:], ('first_write_effect', 'later_write_effect', 'interaction'),
                              strict=True):
            check(row[1], 'late_'+field)
        self.assertEqual(len(seen), 23)
        from tools.plot_route_timing import values
        self.assertEqual(values().shape, (4, 4, 3))

    def test_first_components(self):
        _, archive = read_tables(218, 'first_components.csv')
        note = (ROOT / 'docs' / 'experiments' / '218.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines() if re.match(r'^\|\d', s)]
        self.assertEqual(len(rows), 36)
        seen = set()

        def check(cell, key):
            self.check_interval(cell, archive['primary', key])
            seen.add(key)

        def mean(scope, field):
            return f"{float(archive[scope, field]['mean']):.6f}"

        for i, b in enumerate(('0.50', '0.75', '0.90', '0.99', '1.00')):
            scores, *changes = rows[i:20:5]
            name = 'b='+b
            self.assertEqual(scores, [b, *(mean(name+' lag=1', k) for k in 'FHNT')])
            keys = [('F_minus_T', 'unit_F_minus_T'), ('prior', 'latest'),
                    ('prior_minus_latest', 'interaction')]
            for row, fields in zip(changes, keys, strict=True):
                self.assertEqual(row[0], b)
                for cell, k in zip(row[1:], fields, strict=True):
                    check(cell, name+' '+k)
        for j, c in enumerate(('0.5', '1.0')):
            name = 'b=1.00 c='+c
            for t, row in enumerate(rows[20:27], 2):
                self.assertEqual(row[0], str(t))
                check(row[1+j], name+f' lag={t} F_minus_T')
            for t, row in enumerate(rows[27:]):
                self.assertEqual(row[0], str(t))
                self.assertEqual(row[1+j*2], mean(name+' average', f'J{t}'))
                if t < 2:
                    self.assertEqual(row[2+j*2], '—')
                else:
                    check(row[2+j*2], name+f' J{t}_minus_J1')
        self.assertEqual(len(seen), 58)
        from tools.plot_first_components import values
        split, series = values()
        self.assertEqual(split.shape, (2, 5, 3))
        self.assertEqual(series.shape, (2, 8, 3))

    def test_timed_compare(self):
        self.check_panels(216, 'timed_compare.csv', 'EFSQTBKL',
                          [('E_minus_Q', 'F_minus_Q', 'S_minus_Q'),
                           ('E_minus_T', 'E_minus_F', 'B_minus_Q'),
                           ('F_minus_B', 'T_minus_B', 'interaction'),
                           ('K_minus_F', 'L_minus_Q')], 'EQ')
        from tools.plot_readout import values
        data = values(ROOT / 'timed_compare.csv', [('E_minus_Q', 1), ('F_minus_Q', 1),
                                                    ('S_minus_Q', 1)])
        self.assertEqual(data.shape, (3, 8, 3))

    def test_timed_compare_headlines(self):
        _, archive = read_tables(216, 'timed_compare.csv')
        readme = (ROOT / 'README.md').read_text()
        summary = (ROOT / 'docs' / 'marked_results.md').read_text()
        base = 'base sigma=0.03'
        e, f, s, q = [float(archive[base+' lag=all', field]['mean']) for field in 'EFSQ']
        self.assertIn(f'{e:.5f}から{q:.5f}', readme)
        self.assertIn(f'|元の向き|{e:.5f}|{f:.5f}|', summary)
        self.assertIn(f'|時点を選んで向きを修正|{s:.5f}|**{q:.5f}**|', summary)
        record = archive['primary', base+' E_minus_Q']
        low, high = [float(record[k]) for k in ('joint_lower', 'joint_upper')]
        self.assertIn(f'[{low:.5f}, {high:.5f}]', readme)
        for method, count in zip('EFSB', (8, 8, 8, 6), strict=True):
            effects = [float(row['joint_lower']) for (scope, metric), row in archive.items()
                       if scope == 'primary' and metric.endswith(f' {method}_minus_Q')]
            self.assertEqual(len(effects), 8)
            self.assertEqual(sum(x > 0. for x in effects), count)

    def test_first_correlation(self):
        _, archive = read_tables(221, 'first_correlation.csv')
        note = (ROOT / 'docs' / 'experiments' / '221.md').read_text()
        matches = [s.strip('|').split('|') for s in note.splitlines() if re.match(r'^\|\d+\.\d', s)]
        self.assertEqual(len(matches), 40)
        from examples.two_writes import run
        for row in matches[:2]:
            values = run(float(row[0]))[2]
            self.assertEqual([float(x) for x in row[1:]], [float(f'{v:.6f}') for v in values])
        cells = [(s, b) for s in ('0.00', '0.03') for b in ('0.50', '0.75', '0.90', '0.99', '1.00')]
        for (sigma, b), row in zip(cells, matches[2:12], strict=True):
            name = f'sigma={sigma} b={b}'
            self.assertEqual(row[:2], [sigma, b])
            self.assertEqual(row[2:], [f"{float(archive[name, k]['mean']):.6f}"
                                       for k in 'F H T X P blank_H blank_X'.split()])
        seen = set()
        for rows, fields in [(matches[12:22], ['H_minus_T', 'H_minus_X', 'T_minus_X']),
                             (matches[22:32], ['blank_H_minus_X', 'history']),
                             (matches[32:], ['H_minus_P', 'T_minus_P'])]:
            order = [(s, b) for s, b in cells if len(rows) == 10 or b != '1.00']
            for row, (sigma, b) in zip(rows, order, strict=True):
                self.assertEqual(row[:2], [sigma, b])
                for value, metric in zip(row[2:], fields, strict=True):
                    key = f'sigma={sigma} b={b} {metric}'
                    self.check_interval(value, archive['primary', key])
                    seen.add(key)
        self.assertEqual(len(seen), 66)
        from tools.plot_first_correlation import values
        data = values()
        self.assertEqual(data.shape, (4, 5, 3))
        self.assertEqual(data[2, -1, 0], 0.)

    def test_weak_alignment(self):
        _, archive = read_tables(223, 'weak_alignment.csv')
        with (ROOT / 'weak_alignment_limits.csv').open() as handle:
            theory = {r['path']: r for r in csv.DictReader(handle)}
        note = (ROOT / 'docs' / 'experiments' / '223.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines()
                if s.startswith('|') and s.split('|')[1] in theory]
        self.assertEqual(len(rows), 25)
        for row, path in zip(rows[:5], theory, strict=True):
            self.assertEqual(row[0], path)
            cols = 'two_sign_lower M_K E_R E_K Z_R Z_K C'.split()
            self.assertEqual(row[1:], [f'{float(theory[path][k]):.6f}' for k in cols])
        from tools.plot_weak_alignment import values, WIDTHS
        cells = [('slow', p) for p in WIDTHS]+[(p, 4096) for p in theory if p != 'slow']
        for (path, width), means, effects in zip(cells, rows[5:15], rows[15:], strict=True):
            label = f'{path} p={width}'
            self.assertEqual(means[:2], [path, str(width)])
            self.assertEqual(effects[:2], means[:2])
            cols = 'M_R M_K E_R E_K Z_R Z_K Z_H'.split()
            self.assertEqual(means[2:], [f"{float(archive[label, k]['mean']):.6f}" for k in cols])
            for symbol, text in zip('MEZ', effects[2:], strict=True):
                self.check_interval(text, archive['primary', label+' '+symbol+'_R_minus_K'])
        mse, effect = values()
        self.assertEqual(mse.shape, (4, 7))
        self.assertEqual(effect.shape, (2, 7, 3))

    def test_alignment_gain(self):
        _, archive = read_tables(215, 'alignment_gain.csv')
        note = (ROOT / 'docs' / 'experiments' / '215.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines() if re.match(r'^\|[01]\.\d\|', s)]
        self.assertEqual(len(rows), 8*7)
        keys = [('M_R_minus_K', 'M_I_minus_K', 'M_X_minus_K'),
                ('Q_R_minus_K', 'raw_R_minus_theory', 'raw_K_minus_theory'),
                ('E_R_minus_K', 'E_X_minus_K', 'E_K_minus_H'),
                ('Z_R_minus_K', 'Z_X_minus_K', 'Z_K_minus_H')]
        seen = set()
        for i in range(8):
            beta = '0.5' if i < 4 else '1.0'
            width = str((4, 16, 64, 256)[i % 4])
            name = f'beta={beta} p={width}'
            for row in rows[i::8]:
                self.assertEqual(row[:2], [beta, width])

            def mean(field, t='all'):
                suffix = ' writes' if field.startswith('M_') else f' lag={t}'
                return float(archive[name+suffix, field]['mean'])

            proxies, a, b, losses, c, d, timeline = (row[2:] for row in rows[i::8])
            for values, labels in [(proxies, 'M_R M_I M_K M_X Q_R Q_K'),
                                   (losses, 'E_R E_K E_H Z_R Z_K Z_H')]:
                self.assertEqual(values, [f'{mean(l):.6f}' for l in labels.split()])
            for cells, fields in zip((a, b, c, d), keys, strict=True):
                for value, field in zip(cells, fields, strict=True):
                    key = name+' '+field
                    record = archive['primary', key]
                    scaled = {k: 1000*float(record[k]) for k in ('mean', 'joint_lower', 'joint_upper')}
                    self.check_interval(value, scaled)
                    seen.add(key)
            gaps = [1000*(mean('Z_R', t)-mean('Z_K', t)) for t in (1, 8, 32, 128)]
            self.assertEqual(timeline, [f'{x:+.4f}'.replace('-', '−') for x in gaps])
        self.assertEqual(len(seen), 96)
        from tools.plot_alignment_gain import values
        effects = values()
        self.assertEqual(effects.shape, (3, 8, 3))
        self.assertEqual((effects[..., 1] > 0).sum(axis=1).tolist(), [8, 1, 6])
        self.assertEqual((effects[..., 2] < 0).sum(axis=1).tolist(), [0, 7, 2])

    def test_term_retention(self):
        _, archive = read_tables(220, 'term_retention.csv')
        note = (ROOT / 'docs' / 'experiments' / '220.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines() if re.match(r'^\|[01]\.\d\|', s)]
        self.assertEqual(len(rows), 30)
        seen = set()

        def check(cell, name):
            row = archive['primary', name]
            self.check_interval(cell, {k: 1000*float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')})
            seen.add(name)

        for field in ('F_minus_H', 'H_minus_T'):
            line, = [s for s in note.splitlines() if s.startswith('|'+field.replace('_minus_', ' − ')+'|')]
            check(line.strip('|').split('|')[1], 'first '+field)
        groups = [('middle', '2〜7'), ('late', '8、32、128'),
                  ('dense', '1〜8'), ('sparse', '1、8、32、128')]
        for start, (fields, means) in enumerate([
                ('H D K T O', True), ('H_minus_T H_minus_D K_minus_T', False),
                ('H_minus_K D_minus_T interaction', False), ('T_minus_O', False),
                ('J1 J5 M H D K O', True), ('J1_minus_H M_minus_H M_minus_D', False),
                ('M_minus_K M_minus_O', False), ('J5_minus_H J5_minus_K J5_minus_J1', False)]):
            periods = groups[:2] if start < 4 else groups[2:3] if start == 7 else groups[2:]
            tags = [(c, *t) for c in ('0.5', '1.0') for t in periods]
            for (c, period, text), row in zip(tags, rows[4*start:4*start+4], strict=True):
                label = f'c={c} {period}'
                self.assertEqual(row[:2], [c, text])
                for cell, field in zip(row[2:], fields.split(), strict=True):
                    if means:
                        self.assertEqual(cell, f"{float(archive[label, field]['mean']):.6f}")
                    else:
                        check(cell, label+' '+field)
        self.assertEqual(len(seen), 56)
        from tools.plot_term_retention import values
        effects = values()
        self.assertEqual(effects.shape, (2, 5, 3))
        self.assertTrue((effects[0, 1:, 1] > 0.).all())

    def test_variable_write(self):
        _, archive = read_tables(224, 'variable_write.csv')
        note = (ROOT / 'docs' / 'experiments' / '224.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines()
                if re.match(r'^\|(binary|five|alternate|weak|full|直後|中期|後期)\|', s)]
        self.assertEqual(len(rows), 55)
        from tools.plot_variable_write import TRAJECTORIES, WINDOWS, values
        moving = [(name, w) for name in TRAJECTORIES for w in WINDOWS]
        early = [(k, w) for k, w in moving if w in ('dense', 'sparse')]
        fixed = [(k, w) for k in ('weak', 'full') for w in ('dense', 'sparse')]
        for row, (k, w) in zip(rows[:6], early, strict=True):
            self.assertEqual(row[:2], [k, WINDOWS[w][0]])
            self.assertEqual(row[2:], [f"{float(archive[k+' '+w, m]['mean']):.6f}" for m in 'TPCDJH'])
        seen = set()

        def check(text, name):
            if text == '—':
                self.assertNotIn(('primary', name), archive)
                return
            row = archive['primary', name]
            scaled = {k: 1000*float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')}
            self.check_interval(text, scaled)
            seen.add(name)

        for start, group, fields in [(6, moving, ('T_C', 'P_C', 'D_C')),
                                     (18, moving, ('L_C', 'X_C', 'A_C')),
                                     (30, early, ('J_C', 'H_C')),
                                     (36, fixed, ('P_T', 'D_C'))]:
            for i, (law, w) in enumerate(group):
                row = rows[start+i]
                self.assertEqual(row[:2], [law, WINDOWS[w][0]])
                for cell, pair in zip(row[2:], fields, strict=True):
                    check(cell, f'{law} {w} '+pair.replace('_', '_minus_'))
        for i, (name, title) in enumerate([('first', '直後'), ('middle', '中期'), ('late', '後期')]):
            for j, b in enumerate(('0.50', '0.75', '0.90', '0.99', '1.00')):
                row = rows[40+5*i+j]
                self.assertEqual(row[:2], [title, b])
                for field, cell in zip('TO', row[2:], strict=True):
                    check(cell, f'intervene {name} b={b} {field}_minus_P')
        self.assertEqual(len(seen), 105)
        self.assertEqual(values().shape, (3, 12, 3))

    def test_row_turn(self):
        _, table = read_tables(227, 'row_turn.csv')
        note = (ROOT / 'docs' / 'experiments' / '227.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines() if re.match(r'^\|(17|24|64)\|', s)]
        self.assertEqual(len(rows), 45)
        from tools.plot_row_turn import PATHS, WIDTHS, illustration, values
        from examples.turning_row import example
        for gate, _, risk in example():
            self.assertAlmostEqual(risk, illustration(gate))
        checks = set()
        for i, (p, name) in enumerate((p, name) for p in WIDTHS for name in PATHS):
            label = f'p={p} {name}'
            first, conditions, points = rows[i::15]
            for row in (first, conditions, points):
                self.assertEqual(row[:2], [str(p), name])
            means = ('half', 'three_quarters', 'full', 'peak', 'full_worse', 'probability')
            self.assertEqual(first[2:], [f"{float(table[label, k]['mean']):.6f}" for k in means])
            control = next(s for s in note.splitlines() if s.startswith('|'+name+'|'))
            self.assertEqual(control.split('|')[4], f"{float(table[label, 'peak_rate']['mean']):.6f}")
            for row, fields in [(conditions, ('full_minus_half', 'chance', 'calibration')),
                                (points, ('peak_minus_half', 'peak_minus_three', 'peak_minus_full'))]:
                for cell, metric in zip(row[2:], fields, strict=True):
                    key = label+' '+metric
                    if cell == '—':
                        self.assertNotIn(('primary', key), table)
                        continue
                    record = table['primary', key]
                    self.check_interval(cell, {k: 1000*float(record[k])
                                               for k in ('mean', 'joint_lower', 'joint_upper')})
                    checks.add(key)
        self.assertEqual(len(checks), 84)
        effects = values()
        self.assertEqual(effects.shape, (15, 3))
        self.assertEqual((effects[:, 2] < 0.).sum(), 2)
        self.assertEqual((effects[:, 1] > 0.).sum(), 8)

    def test_value_dimension(self):
        _, archive = read_tables(214, 'value_dimension.csv')
        note = (ROOT / 'docs' / 'experiments' / '214.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines() if re.match(r'^\|[01]\.\d\|', s)]
        self.assertEqual(len(rows), 46)
        rates = ('0.5', '1.0')
        from tools.plot_value_dimension import WIDTHS, values
        cells = [(b, str(p)) for b in rates for p in WIDTHS]
        seen = set()

        def levels(data, keys, source):
            self.assertEqual(data, [f"{float(archive[source+' lag=all', k]['mean']):.6f}"
                                    for k in keys.split()])

        def effects(data, keys, prefix):
            for text, k in zip(data, keys.split(), strict=True):
                name = prefix+' '+k
                seen.add(name)
                self.check_interval(text, archive['primary', name])

        for i, (b, p) in enumerate(cells):
            label = f'beta={b} p={p}'
            for start in (0, 10, 20, 34):
                self.assertEqual(rows[start+i][:2], [b, p])
            levels(rows[i][2:], 'E Z H B P C', label)
            effects(rows[10+i][2:], 'E_minus_Z Z_minus_C Z_minus_H', label)
            effects(rows[20+i][2:], 'Z_minus_B B_minus_P P_minus_C', label)
            effects(rows[34+i][2:], 'H_minus_C C_minus_J_C', label)
        for i, b in enumerate(rates):
            label = 'beta='+b
            for start in (30, 32, 44):
                self.assertEqual(rows[start+i][0], b)
            levels(rows[30+i][1:], 'J_E J_Z J_C proxy_bias_squared', label+' limit')
            effects(rows[32+i][1:], 'J_E_minus_J_Z J_Z_minus_J_C', label)
            effects(rows[44+i][1:], 'moment_error proxy_error Z_error_to_limit Z_minus_C',
                    label+' p4_minus_p1024')
        self.assertEqual(len(seen), 92)
        self.assertEqual(values().shape, (2, 2, 6, 3))

    def test_projection_energy(self):
        from tools.plot_projection_energy import LAWS, LEVELS, WINDOWS, values
        _, archive = read_tables(226, 'projection_energy.csv')
        note = (ROOT / 'docs' / 'experiments' / '226.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines()
                if re.match(r'^\|(binary|five|alternate|weak|full|直後|中期|後期)\|', s)]
        self.assertEqual(len(rows), 74)
        seen = set()

        def check(cells, prefix, fields):
            for cell, method in zip(cells, fields, strict=True):
                key = prefix+' '+method
                r = archive['primary', key]
                self.check_interval(cell, {k: 1000*float(r[k]) for k in ('mean', 'joint_lower', 'joint_upper')})
                seen.add(key)

        for i, (law, s, w) in enumerate((law, s, w) for law in [*LAWS, 'weak', 'full']
                                        for s in LEVELS for w in WINDOWS):
            label = f'{law} sigma={s} {w}'
            expected = [law, s, WINDOWS[w]]
            if law in LAWS:
                first, second, third = rows[i:36:12]
                for row in (first, second, third):
                    self.assertEqual(row[:3], expected)
                self.assertEqual(first[3:], [f"{float(archive[label, k]['mean']):.6f}" for k in 'CTPBAL'])
                check(second[3:], label, ('C_minus_B', 'T_minus_B', 'P_minus_B'))
                check(third[3:], label, ('A_minus_B', 'L_minus_B'))
            else:
                row = rows[24+i]
                self.assertEqual(row[:3], expected)
                check(row[3:], label, ('T_minus_P', 'C_minus_B'))
        for i, level in enumerate(LEVELS):
            for j, (part, title) in enumerate([('first', '直後'), ('middle', '中期'), ('late', '後期')]):
                for k, rate in enumerate(('0.50', '0.75', '0.90', '0.99', '1.00')):
                    row = rows[44+15*i+5*j+k]
                    self.assertEqual(row[:2], [title, rate])
                    check(row[2:], f'intervene sigma={level} {part} b={rate}', ('T_minus_P', 'angle', 'length'))
        self.assertEqual(len(seen), 166)
        effects = values()
        self.assertEqual(effects.shape, (3, 12, 3))
        self.assertEqual((effects[..., 1] > 0.).sum(1).tolist(), [12, 12, 11])

    def test_projected_recall_example(self):
        import csv
        from examples.projected_recall import run, TEST
        import numpy as np
        sample = run(TEST[:8])
        with (ROOT/'projection_energy_pairs.csv').open() as stream:
            reader = csv.DictReader(stream)
            rows = [next(reader) for _ in range(len(sample))]
        self.assertEqual([int(row['seed']) for row in rows], list(TEST[:8]))
        for i, sigma in enumerate(('0.03', '0.30')):
            for window, times in [('dense', list(range(8))), ('sparse', [0, 7, 8, 9])]:
                expected = [float(row[f'five sigma={sigma} {window} C_minus_B']) for row in rows]
                actual = sample[:, i][:, times].mean(1)
                np.testing.assert_allclose(actual[:, 0]-actual[:, 1], expected, rtol=0., atol=1e-13)

    def test_conditional_write(self):
        from tools.plot_conditional_write import HIGH, LEVELS, WINDOWS, values
        _, archive = read_tables(229, 'conditional_write.csv')
        note = (ROOT / 'docs' / 'experiments' / '229.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines()
                if re.match(r'^\|(?:0.75|1.00|0.03|0.30|共通)\|', s)]
        self.assertEqual(len(rows), 67)
        seen = set()
        laws = ('below', 'above', 'coin')

        def intervals(row, fields):
            for text, name in zip(row, fields, strict=True):
                source = archive['primary', name]
                record = {k: 1000*float(source[k]) for k in ('mean', 'joint_lower', 'joint_upper')}
                self.check_interval(text, record)
                seen.add(name)

        def check_parts(start, windows):
            cells = [(h, s, w, label) for h in HIGH for s in LEVELS for w, label in windows.items()]
            for i, (h, s, w, label) in enumerate(cells):
                tag = f'high={h} sigma={s} {w}'
                row = rows[start+i]
                self.assertEqual(row[:3], [h, s, label])
                fields = ['below_minus_above', 'current', 'past']
                if start == 26:
                    intervals(row[3:], [tag+' '+k for k in fields])
                    continue
                expected = [f"{float(archive[tag+' '+law, 'B']['mean']):.6f}" for law in laws]
                self.assertEqual(row[3:], expected)
                for extra, cols in [(8, ['below_minus_above', 'below_minus_coin', 'above_minus_coin']),
                                    (16, ['current', 'past'])]:
                    self.assertEqual(rows[extra+i][:3], row[:3])
                    intervals(rows[extra+i][3:], [tag+' '+k for k in cols])
                for j, law in enumerate(laws):
                    comparisons = rows[34+3*i+j]
                    self.assertEqual(comparisons[:4], row[:3]+[law])
                    intervals(comparisons[4:], [f'{tag} {law} {k}_minus_B' for k in 'TPC'])

        check_parts(0, WINDOWS)
        check_parts(26, {'middle': '中期', 'late': '後期'})
        for j, level in enumerate(LEVELS):
            self.assertEqual(rows[24+j][0], level)
            intervals(rows[24+j][1:], [f'sigma={level} first below_minus_above'])
            for i, (w, label) in enumerate(WINDOWS.items()):
                row = rows[58+2*j+i]
                self.assertEqual(row[:2], [level, label])
                intervals(row[2:], [f'sigma={level} {w} {law} full_minus_partial' for law in laws])
        codes = [(h, name) for h in HIGH for name in laws if h == '0.75' or name != 'coin']
        for row, (h, name) in zip(rows[62:], codes, strict=True):
            self.assertEqual(row[:2], [h if name != 'coin' else '共通', name])
            intervals(row[2:], [f'high={h} {name} {k}_minus_half' for k in ('fraction', 'repeat')])
        self.assertEqual(len(seen), 160)
        self.assertEqual((values()[..., 2] < 0).sum(1).tolist(), [7, 8, 3])

    def test_pooled_compare(self):
        _, archive = read_tables(219, 'pooled_compare.csv')
        note = (ROOT / 'docs' / 'experiments' / '219.md').read_text()
        entries = [s.strip('|').split('|') for s in note.splitlines()
                   if re.match(r'^\|(pulse|edge|smooth)\|', s)]
        from tools.plot_pooled_compare import CONDITIONS, values
        self.assertEqual(len(entries), 80)
        seen = set()

        def compare(text, name):
            item = archive['primary', name]
            self.assertEqual(item['seeds'], '1024')
            row = {k: 1000*float(item[k]) for k in ('mean', 'joint_lower', 'joint_upper')}
            self.check_interval(text, row)
            seen.add(name)

        for i, cell in enumerate(CONDITIONS):
            law, b, s = cell
            name = f'{law} beta={b} sigma={s}'

            def mean(k, lag='all'):
                return float(archive[f'{name} lag={lag}', k]['mean'])

            for start in (0, 12, 24, 36, 48, 68):
                self.assertEqual(entries[start+i][:3], list(cell))
            self.assertEqual(entries[i][3:], [f'{mean(k):.6f}' for k in ('E', 'S', 'Q', 'B16')])
            for start, cols in [(12, 'E_minus_Q S_minus_Q'), (24, 'S_minus_B16 Q_minus_B16'),
                                (36, 'B4_minus_B16 L15_minus_B16 X16_minus_B16'),
                                (48, 'A16_minus_B16')]:
                for text, k in zip(entries[start+i][3:], cols.split(), strict=True):
                    compare(text, name+' '+k)
            if i >= 4:
                self.assertEqual(entries[56+i][:3], list(cell))
                compare(entries[56+i][3], name+' shift')
            by_time = [1000*(mean('Q', j)-mean('B16', j)) for j in (1, 8, 32, 128)]
            self.assertEqual(entries[68+i][3:], [f'{x:+.4f}'.replace('-', '−') for x in by_time])
        self.assertEqual(len(seen), 104)
        self.assertEqual(values().shape, (3, 12, 3))

    def test_blend_energy(self):
        from tools.plot_blend_energy import LAWS, LEVELS, values
        from tools.plot_blend_reference import values as calibration
        _, archive = read_tables(230, 'blend_energy.csv')
        note = (ROOT/'docs'/'experiments'/'230.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines()
                if re.match(r'^\|(?:five|(?:coin|below|above)(?:75|100))\|', s)]
        self.assertEqual(len(rows), 112)
        seen = set()
        times = [('all', '10時点'), ('sparse', '4時点')]
        cells = [(law, s, w, title) for w, title in times for law in LAWS for s in LEVELS]
        for i, (law, s, w, title) in enumerate(cells):
            tag = f'{law} sigma={s} {w}'
            for row in rows[i::28]:
                self.assertEqual(row[:3], [law, s, title])
            self.assertEqual(rows[i][3:], [f"{float(archive[tag, k]['mean']):.6f}" for k in 'TPBFGHI'])
            for offset, fields in [(28, ['BH', 'BG', 'GH']), (56, ['TH', 'PH', 'FH']), (84, ['IH'])]:
                for text, (left, right) in zip(rows[i+offset][3:], fields, strict=True):
                    key = f'{tag} {left}_minus_{right}'
                    record = archive['primary', key]
                    self.check_interval(text, {k: 1000*float(record[k]) for k in
                                               ('mean', 'joint_lower', 'joint_upper')})
                    seen.add(key)
        self.assertEqual(len(seen), 196)
        self.assertEqual((values()[..., 1] > 0).sum(1).tolist(), [14, 13, 14])
        weights, close = calibration()
        self.assertEqual(weights.shape, (2, 5, 11))
        self.assertEqual(close.sum(), 4)
        self.assertTrue(close[:, -1, 8:10].all())

    def test_blended_recall_example(self):
        import numpy as np
        from examples.blended_recall import TEST, run, load
        with (ROOT/'blend_energy_pairs.csv').open() as stream:
            reader = csv.DictReader(stream)
            rows = [next(reader) for _ in range(8)]
        sample = run(TEST[:8], load(ROOT/'blend_reference.csv'))
        self.assertEqual([int(row['seed']) for row in rows], list(TEST[:8]))
        for j, sigma in enumerate(('0.03', '0.30')):
            for period, times in [('all', list(range(10))), ('sparse', [0, 7, 8, 9])]:
                x = sample[:, j][:, times].mean(1)
                for i, k in [(0, 1), (0, 2), (1, 2)]:
                    tag = f"five sigma={sigma} {period} {'BGH'[i]}_minus_{'BGH'[k]}"
                    expected = [float(row[tag]) for row in rows]
                    np.testing.assert_allclose(x[:, i]-x[:, k], expected, atol=1e-13, rtol=0.)

    def test_guarded_tradeoff(self):
        from tools.plot_guarded_tradeoff import CELLS, values
        _, archive = read_tables(231, 'guarded_tradeoff.csv')
        note = (ROOT/'docs'/'experiments'/'231.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines() if re.match(r'^\|0\.\d{4}\|', s)]
        groups = [('joint', ('OU', 'OH', 'UH')), ('joint', ('IH', 'IM', 'MH')),
                  ('new', ('IH', 'IM', 'MH')), ('old', ('IH', 'IM', 'MH')),
                  ('movement', ('IH', 'IM', 'MH')), ('joint', ('BH', 'NH', 'BM')),
                  ('joint', ('OM', 'UM', 'NM')), ('mark', ('NH',)),
                  ('new', ('UH', 'UM')), ('old', ('UH', 'UM'))]
        self.assertEqual(len(rows), (3+len(groups))*len(CELLS))
        seen = set()
        for i, (a, r) in enumerate(CELLS):
            tag = f'a={a} r={r}'.replace('−', '-')
            for row in rows[i::8]:
                self.assertEqual(row[:2], [a, r])
            for j, field in enumerate(('joint', 'new', 'old')):
                expect = [f"{float(archive[tag+' '+k, field]['mean']):.6f}" for k in 'NBOUIHM']
                self.assertEqual(rows[8*j+i][2:], expect)
            for j, (field, pairs) in enumerate(groups):
                for text, (left, right) in zip(rows[24+8*j+i][2:], pairs, strict=True):
                    key = f'{tag} {field} {left}_minus_{right}'
                    self.check_interval(text, archive['primary', key])
                    seen.add(key)
        self.assertEqual(len(seen), 208)
        data = values()
        self.assertEqual((data[..., 1] > 0).sum(1).tolist(), [4, 8, 8])
        self.assertEqual((data[..., 2] < 0).sum(1).tolist(), [4, 0, 0])

    def test_alignment_parts(self):
        from tools.plot_alignment_parts import CELLS, values
        _, archive = read_tables(222, 'alignment_parts.csv')
        note = (ROOT/'docs'/'experiments'/'222.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines() if re.match(r'^\|[01]\.\d\|', s)]
        self.assertEqual(len(rows), 72)
        seen = set()

        def check(entries, tag, keys):
            for text, k in zip(entries, keys, strict=True):
                name = tag+' '+k
                record = archive['primary', name]
                self.check_interval(text, {j: 1000*float(record[j]) for j in
                                           ('mean', 'joint_lower', 'joint_upper')})
                seen.add(name)

        fields = ('R_minus_K', 'angle', 'size')
        for i, (b, p, m) in enumerate(CELLS):
            tag = f'beta={b} p={p} {m}'
            for start in (0, 16, 32, 48):
                self.assertEqual(rows[start+i][:3], [b, p, m])
            levels = [f"{float(archive[tag+' lag=all', k]['mean']):.6f}" for k in 'RDLK']
            self.assertEqual(rows[i][3:], levels)
            check(rows[16+i][3:], tag, fields)
            for start, arm in [(32, 'D'), (48, 'L')]:
                check(rows[start+i][3:], tag, ('R_minus_'+arm, 'K_minus_'+arm))
            if m == 'E':
                shift = rows[64+i//2]
                self.assertEqual(shift[:3], [b, p, 'Z − E'])
                check(shift[3:], f'beta={b} p={p} Z_minus_E', fields)
        self.assertEqual(len(seen), 136)
        data = values()
        self.assertEqual(data.shape, (3, 16, 3))
        self.assertEqual((data[0, :, 1] > 0.).sum(), 7)
        self.assertEqual((data[0, :, 2] < 0.).sum(), 9)
        sign = (data[1:, :, 1] > 0.).astype(int)-(data[1:, :, 2] < 0.).astype(int)
        self.assertEqual((sign.sum(0) == 2).sum(), 5)
        self.assertEqual((sign.sum(0) == -2).sum(), 2)
        self.assertEqual((sign.prod(0) < 0).sum(), 5)

    def test_row_transport(self):
        from tools.plot_row_transport import CELLS, values
        _, archive = read_tables(217, 'row_transport.csv')
        note = (ROOT/'docs'/'experiments'/'217.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines() if re.match(r'^\|\d', s)]
        self.assertEqual(len(rows), 46)
        seen = set()

        def check(entries, tag, keys):
            for text, key in zip(entries, keys, strict=True):
                metric = tag+' '+key
                self.check_interval(text, archive['primary', metric])
                seen.add(metric)

        for i, (p, b) in enumerate(CELLS):
            tag = f'p={p} beta={b}'
            for start in (0, 12, 24):
                self.assertEqual(rows[start+i][:2], [p, b])
            levels = [f"{float(archive[tag+' lag=all', k]['mean']):.6f}"
                      for k in ('A', 'P', 'D', 'Z', 'P0', 'G0', 'G')]
            self.assertEqual(rows[i][2:], levels)
            check(rows[12+i][2:], tag, ('A_minus_P', 'Z_minus_P', 'Z_minus_D'))
            check(rows[24+i][2:], tag, ('P_minus_D', 'P_minus_P0'))
            if int(p) > 16:
                row = rows[38+i-6]
                self.assertEqual(row[:2], [p, b])
                check(row[2:3], tag, ('P0_minus_G0',))
                self.assertEqual(row[3:], [f"{float(archive[tag+' lag=128', 'norm_squared']['mean']):.6f}"])
        for j, b in enumerate(('0.5', '1.0')):
            for start, fields in [(36, ('noise_16_minus_15', 'noise_16_minus_17')),
                                  (44, ('norm_17_minus_24', 'norm_24_minus_64'))]:
                self.assertEqual(rows[start+j][0], b)
                check(rows[start+j][1:], 'beta='+b, fields)
        self.assertEqual(len(seen), 74)
        data = values()
        self.assertEqual(data.shape, (3, 12, 3))
        self.assertEqual((data[:, :, 1] > 0.).sum(1).tolist(), [12, 3, 12])
        self.assertEqual((data[1, :, 2] < 0.).sum(), 9)

    def test_dual_read(self):
        from examples.write_query import run
        from tools.plot_dual_read import CELLS, values
        _, archive = read_tables(228, 'dual_read.csv')
        note = (ROOT/'docs'/'experiments'/'228.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines() if re.match(r'^\|\d', s)]
        self.assertEqual(len(rows), 72)
        seen = set()
        tests = [('P_minus_K', 'D_minus_K', 'N_minus_K'),
                 ('U_minus_K', 'W_minus_K', 'K_minus_P0'),
                 ('raw_minus_risk',), ('excess', 'gap_minus_excess')]
        for i, (p, b, s) in enumerate(CELLS):
            tag = f'p={p} beta={b} sigma={s}'
            self.assertEqual(rows[i][:3], [p, b, s])
            self.assertEqual(rows[i][3:], [f"{float(archive[tag+' lag=all', k]['mean']):.6f}"
                                          for k in ('P', 'D', 'N', 'K', 'U', 'W', 'P0')])
            for j, keys in enumerate(tests):
                if j == 3 and int(p) <= 16:
                    continue
                index = (j+1)*16+i-(8 if j == 3 else 0)
                self.assertEqual(rows[index][:3], [p, b, s])
                for label, key in zip(rows[index][3:], keys, strict=True):
                    name = tag+' '+key
                    record = archive['primary', name]
                    self.check_interval(label, record)
                    if key == 'raw_minus_risk':
                        self.assertLessEqual(float(record['joint_lower']), 0.)
                        self.assertGreaterEqual(float(record['joint_upper']), 0.)
                    else:
                        self.assertGreater(float(record['joint_lower']), 0.)
                    seen.add(name)
        self.assertEqual(len(seen), 128)
        data = values()
        self.assertEqual(data.shape, (3, 16, 3))
        self.assertTrue((data[:, :, 1] > 0.).all())
        memory, observed, output, code = run()
        self.assertEqual(code.shape, (1, 4))
        self.assertEqual(output.shape, (1, 12))
        self.assertTrue((output == memory.read(observed).output).all())

    def test_probe_compare(self):
        from examples.previous_key import read_pair
        from tools.plot_probe_compare import CELLS, values
        rows, archive = read_tables(225, 'probe_compare.csv')
        note = (ROOT/'docs'/'experiments'/'225.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines() if re.match(r'^\|[01]\.\d\|', s)]
        self.assertEqual(len(rows), 72)
        seen = set()
        grid = [
            ('M_R_minus_L', 'M_K_minus_L', 'M_K_minus_G'),
            ('M_L_minus_G', 'Q_L_minus_G'),
            ('raw_L_minus_risk', 'raw_G_minus_risk'),
            ('E_R_minus_L', 'E_K_minus_L', 'E_L_minus_G'),
            ('Z_R_minus_L', 'Z_K_minus_L', 'Z_L_minus_G'),
            ('E_G_minus_H', 'Z_G_minus_H')]
        for i, (b, p) in enumerate(CELLS):
            tag = f'beta={b} p={p}'
            for start in range(0, 72, 8):
                self.assertEqual(rows[start+i][:2], [b, p])
            for j, name in enumerate('MEZ'):
                fields = 'RKLG' if name == 'M' else 'RKLGH'
                group = tag+(' writes' if name == 'M' else ' lag=all')
                self.assertEqual(rows[8*j+i][2:],
                                 [f"{float(archive[group, name+'_'+k]['mean']):.6f}" for k in fields])
            for j, keys in enumerate(grid):
                for label, k in zip(rows[24+8*j+i][2:], keys, strict=True):
                    name = tag+' '+k
                    record = archive['primary', name]
                    self.check_interval(label, {f: 1000*float(record[f]) for f in
                                                ('mean', 'joint_lower', 'joint_upper')})
                    seen.add(name)
        self.assertEqual(len(seen), 120)
        first, refined = read_pair(.5)
        self.assertAlmostEqual(first, .533892, places=6)
        self.assertAlmostEqual(refined, .6)
        for value in read_pair(1.):
            self.assertAlmostEqual(value, .6)
        data = values()
        self.assertEqual(data.shape, (3, 8, 3))
        self.assertEqual((data[:, :, 1] > 0.).sum(1).tolist(), [8, 3, 4])
        self.assertEqual((data[:, :, 2] < 0.).sum(1).tolist(), [0, 4, 4])

    def test_guarded_sequence(self):
        from examples.guarded_history import run
        from tools.plot_guarded_sequence import CELLS, values
        rows, archive = read_tables(232, 'guarded_sequence.csv')
        self.assertEqual(len(rows), 44)
        changes = ('OU', 'IH', 'MH', 'IM')
        parts = ('IH', 'HT', 'IT', 'MT')
        groups = [('lag=1 joint', changes), ('lag=128 joint', changes),
                  ('change joint', changes), ('lag=128 joint', ('HT', 'IT', 'MT')),
                  ('lag=128 joint', ('UT', 'OT', 'NT')), ('lag=128 new', parts),
                  ('lag=128 old', parts), ('lag=128 prefix', parts), ('lag=128 mark', ('NT',))]
        seen = set()
        for i, (a, r) in enumerate(CELLS):
            tag = f'a={a} r={r}'

            def delta(field, pair):
                return archive['primary', f'{tag} {field} {pair[0]}_minus_{pair[1]}']

            for row in rows[i::4]:
                self.assertEqual(row[:2], [a, r.replace('-', '−')])
            self.assertEqual(rows[i][2:], [
                f"{float(archive[tag+' lag=128 '+m, 'joint']['mean']):.6f}" for m in 'NOUIHTM'])
            for j, (field, pairs) in enumerate(groups, 1):
                for text, pair in zip(rows[4*j+i][2:], pairs, strict=True):
                    record = delta(field, pair)
                    self.check_interval(text, record)
                    self.assertGreater(float(record['joint_lower'])*float(record['joint_upper']), 0.)
                    seen.add(record['metric'])
            new, before, past = [float(delta('lag=128 '+k, 'HT')['mean'])
                                 for k in ('new', 'prefix', 'old')]
            late = (190*past-63*before)/127
            weight = (new+late)/(late-before)
            self.assertTrue(63/190 < weight < 1.)
            self.assertEqual(rows[40+i][2:], [f'{late:+.6f}', f'{weight:.4%}'])
            self.assertGreater(float(delta('lag=1 joint', 'IM')['joint_lower']), 0.)
            self.assertLess(float(delta('lag=128 joint', 'IM')['joint_upper']), 0.)
            self.assertLess(float(delta('change joint', 'IM')['joint_upper']), 0.)
        self.assertEqual(len(seen), 124)
        data = values()
        self.assertTrue((data[:2, :, 1] > 0.).all())
        self.assertTrue((data[2:, :, 2] < 0.).all())
        for lag, count, mark, loss in run():
            self.assertEqual(count, lag+2)
            self.assertAlmostEqual(mark[0], .6)
            self.assertAlmostEqual(mark[1], .8)
            self.assertGreaterEqual(loss, 0.)

    def test_probe_phases(self):
        from examples.measured_start import run
        from tools.plot_probe_phases import values
        _, archive = read_tables(235, 'probe_phases.csv')
        note = (ROOT/'docs'/'experiments'/'235.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines() if re.match(r'^\|[01]\.\d\|', s)]
        self.assertEqual(len(rows), 72)
        both = ('LL_minus_XL', 'GG_minus_XG', 'HH_minus_XH')
        halves = ('LL_minus_GL', 'LG_minus_GG', 'LL_minus_LG', 'GL_minus_GG')
        full = [tuple(m+'_'+k for k in both) for m in 'EZD']
        partial = [tuple(m+'_'+k for k in halves) for m in 'EZ']
        partial += [('E_XL_minus_XG', 'E_XG_minus_XH', 'Z_XL_minus_XG', 'Z_XG_minus_XH'),
                    ('E_interaction', 'Z_interaction')]
        seen = set()
        for i in range(8):
            b = '0.5' if i < 4 else '1.0'
            p = ('4', '16', '64', '256')[i % 4]
            tag = f'beta={b} p={p}'

            def match(index, keys, scale=1):
                row = rows[index+i]
                self.assertEqual(row[:2], [b, p])
                for cell, key in zip(row[2:], keys, strict=True):
                    record = archive['primary', tag+' '+key]
                    self.check_interval(cell, {k: scale*float(record[k]) for k in
                                               ('mean', 'joint_lower', 'joint_upper')})
                    seen.add(record['metric'])

            for j, modes in [(0, 'E_GG E_XG Z_GG Z_XG D_GG D_XG'), (56, 'D_HH D_XH predicted')]:
                self.assertEqual(rows[j+i], [b, p]+[
                    f"{float(archive[tag+' lag=all', k]['mean']):.6f}" for k in modes.split()])
            for j, keys in enumerate(full, 1):
                match(j*8, keys)
                for key in keys:
                    self.assertGreater(float(archive['primary', tag+' '+key]['joint_lower']), 0.)
            match(32, ('E_LL_minus_GG', 'Z_LL_minus_GG'), 1000)
            if i < 4:
                for j, keys in enumerate(partial):
                    match(40+4*j, keys, 1000)
            match(64, ('calibration',))
            check = archive['primary', tag+' calibration']
            self.assertLessEqual(float(check['joint_lower']), 0.)
            self.assertGreaterEqual(float(check['joint_upper']), 0.)
        self.assertEqual(len(seen), 152)
        data = values()
        self.assertTrue((data[0, :, 2] < 0.).all())
        self.assertTrue((data[1:, :, 1] > 0.).all())
        memory, results = run()
        self.assertEqual(sum(item.size for item in memory[1:]), 9)
        self.assertEqual(len(results), 4)

    def test_history_rank(self):
        from examples.sketched_history import run
        from tools.plot_history_rank import CELLS, values
        entries, archive = read_tables(234, 'history_rank.csv')
        self.assertEqual(len(entries), 44)
        methods = ('I', 'T', 'S1', 'S2', 'S4', 'S8', 'A4', 'F4')
        comparisons = [('joint', ('I-T', 'I-S1', 'I-S2')), ('joint', ('I-S4', 'I-S8')),
                       ('retain', methods[2:6]), ('joint', ('S1-S2', 'S2-S4', 'S4-S8')),
                       ('joint', ('S1-T', 'S2-T', 'S4-T', 'S8-T')),
                       ('joint', ('A4-S4', 'F4-S4', 'I-F4', 'F4-T'))]
        comparisons += [(field, ('I-S4', 'S4-T', 'A4-S4', 'F4-S4'))
                        for field in ('new', 'old', 'prefix')]
        seen = set()
        for i, (_, a, r) in enumerate(CELLS[:4]):
            tag = f'a={a} r={r}'
            for row in entries[i::4]:
                self.assertEqual(row[:2], [a, r.replace('-', '−')])
            losses = [float(archive[tag+' lag=128 '+m, 'joint']['mean']) for m in methods]
            self.assertEqual(entries[i][2:], [f'{v:.6f}' for v in losses])
            retained = [(losses[0]-v)/(losses[0]-losses[1]) for v in losses[2:6]]
            self.assertEqual(entries[12+i][2:], [f'{v:.2%}'.replace('-', '−') for v in retained])
            for j, (field, pairs) in enumerate(comparisons, 1):
                row = entries[(j+(j > 2))*4+i]
                for cell, pair in zip(row[2:], pairs, strict=True):
                    key = tag+' '+field+' '+pair.replace('-', '_minus_')
                    record = archive['primary', key]
                    self.check_interval(cell, record)
                    self.assertGreater(float(record['joint_lower'])*float(record['joint_upper']), 0.)
                    seen.add(key)
        self.assertEqual(len(seen), 128)
        data = values()
        self.assertEqual(data.shape, (3, 16, 3))
        self.assertEqual([int((v > 0.).sum()) for v in data[1, :, 1].reshape(4, 4)], [0, 0, 2, 4])
        self.assertEqual(int((data[2, -4:, 1] > 0.).sum()), 3)
        sketch, error = run()
        self.assertEqual(sketch.factor.size, 12)
        self.assertLess(error, 1.e-12)

    def test_turn_limit(self):
        from examples.amplifying_keys import run
        from tools.plot_turn_limit import CELLS, values
        from tools.verify_turn_limit import scalar_path
        entries, archive = read_tables(233, 'turn_limit.csv')
        self.assertEqual(len(entries), 28)
        fields = ['lag=1 joint', 'lag=128 joint', 'lag=128 new', 'lag=128 old',
                  'lag=128 pre', 'lag=128 size']
        seen, counts = set(), {m: [0]*4 for m in 'MRIT'}
        for i, (a, r) in enumerate(CELLS):
            tag = f'a={a} r={r}'
            for row in entries[i::4]:
                self.assertEqual(row[:2], [a, r.replace('-', '−')])
            self.assertEqual(entries[i][2:], [
                f"{float(archive[tag+' lag=128 '+m, 'joint']['mean']):.6f}" for m in 'MLRIT'])
            for j, field in enumerate(fields):
                for text, m in zip(entries[4*(j+1)+i][2:], 'MRIT', strict=True):
                    key = f'{tag} {field} {m}_minus_L'
                    record = archive['primary', key]
                    self.check_interval(text, record)
                    self.assertGreater(float(record['joint_lower'])*float(record['joint_upper']), 0.)
                    if j >= 2:
                        ref = archive['primary', f'{tag} lag=128 joint {m}_minus_L']
                        count = float(record['mean'])*float(ref['mean']) > 0.
                        counts[m][j-2] += int(count)
                    seen.add(key)
        self.assertEqual(len(seen), 96)
        note = (ROOT/'docs'/'experiments'/'233.md').read_text()
        for m, results in counts.items():
            self.assertIn('|'+m+'|'+'|'.join(map(str, results))+'|', note)
        data = values()
        self.assertTrue((data[0, 0, :, 2] < 0.).all())
        self.assertTrue((data[0, 1, :, 1] > 0.).all())
        self.assertTrue((data[1, 0, :, 1] > 0.).all())
        self.assertTrue((data[1, 1, :, 2] < 0.).all())
        final = run()[-1]
        self.assertAlmostEqual(final[1]/scalar_path(128)[-1], 1., 10)
        self.assertEqual([f'{v:.3f}' for v in final[2:4]], ['2.128', '1.870'])

    def test_width_selection(self):
        import numpy as np
        from tools.plot_width_selection import METRICS, values
        note = (ROOT/'docs'/'experiments'/'208.md').read_text()
        with (ROOT/'width_selection_pairs.csv').open() as f:
            pairs = list(csv.DictReader(f))
        with (ROOT/'width_selection.csv').open() as f:
            summary = {r['metric']: r for r in csv.DictReader(f)}
        data = values()
        self.assertEqual(data.shape, (6, 3))
        self.assertEqual(len(pairs), int(summary['both_gap']['common']))
        ids = [int(r['seed']) for r in pairs]
        self.assertEqual(ids, sorted(set(ids)))
        self.assertTrue(all(724000 <= seed < 789536 for seed in ids))

        def column(key):
            return np.array([float(r[key]) for r in pairs])

        def signed(x):
            return f'{x:+.3f}'.replace('-', '−')

        np.testing.assert_allclose(column('both_gap')+column('one_gap'), column('either_gap'),
                                   rtol=0., atol=1.e-17)
        np.testing.assert_allclose(column('midpoint_gap'), .5*column('either_gap')+
                                   column('curvature_credit'), rtol=0., atol=1.e-17)
        self.assertTrue((column('curvature_credit') >= 0.).all())
        for i, key in enumerate(METRICS):
            mean, lo, hi = data[i+1]
            self.assertIn(f'|{signed(mean)}|[{signed(lo)}, {signed(hi)}]|', note)
            x = column(key)*1.e9
            self.assertAlmostEqual(x.mean(), mean, 10)
            rest = (x.sum()-x)/(len(x)-1)
            self.assertIn(f'|{signed(rest.min())}|{signed(rest.max())}|', note)
        for group in ['both', 'one']:
            totals = [int(column(group+'_'+k).sum()) for k in ('pairs', 'different', 'affected')]
            self.assertIn('|'+'|'.join(f'{v:,}' for v in totals)+'|', note)
        for key in ['predicted_both', 'predicted_one', 'predicted_midpoint', 'curvature_credit']:
            self.assertIn('|'+signed(column(key).mean()*1.e9)+'|', note)

    def test_prefix_weight(self):
        import numpy as np
        from tools.plot_prefix_weight import CASES, CENTERS, SHARES, crossing, losses, values
        rows, archive = read_tables(237, 'prefix_weight.csv')
        self.assertEqual(len(rows), 44)
        data = values()
        roots = crossing(data)
        matched = losses(data, SHARES)
        self.assertTrue((abs(roots-CENTERS) < .03).all())
        seen = set()
        short = ('H_minus_T', 'T_minus_P', 'P_minus_F')
        pairs = ('H_minus_T', 'H_minus_P', 'T_minus_P', 'H_minus_F', 'T_minus_F', 'P_minus_F')
        for i, tag in enumerate(CASES):
            a, r = (v.split('=')[1].replace('-', '−') for v in tag.split())

            def test_group(start, keys, offset=2):
                row = rows[i+start]
                self.assertEqual(row[:2], [a, r])
                for cell, field in zip(row[offset:], keys, strict=True):
                    record = archive['primary', tag+' '+field]
                    self.check_interval(cell, record)
                    seen.add(record['metric'])

            test_group(0, ('slope', 'below', 'above'), 4)
            self.assertEqual(rows[i][2:4], [f'{CENTERS[i]-.03:.3f}〜{CENTERS[i]+.03:.3f}',
                                            f'{roots[i]:.6f}'])
            self.assertEqual(rows[i+4], [a, r]+[f'{m:.6f}' for m in matched[i, :, 1]])
            for h, f in enumerate(['uniform', 'matched', 'early']):
                test_group(8+h*8, [f+' '+k for k in pairs[:3]])
                test_group(12+h*8, [f+' '+k for k in pairs[3:]])
            for h, f in enumerate(['new', 'prefix', 'later']):
                test_group(32+h*4, [f+' '+k for k in short])
            for field, sign in [('slope', 1), ('below', 1), ('above', -1)]:
                col = 'joint_lower' if sign == 1 else 'joint_upper'
                self.assertGreater(sign*float(archive['primary', tag+' '+field][col]), 0.)
        self.assertEqual(len(seen), 120)
        for f, scores in zip(['uniform', 'matched', 'early'],
                             [(0, 0, 1), (4, 4, 4), (2, 0, 4)], strict=True):
            result = []
            for targets in [('H_minus_P', 'T_minus_P'), ('H_minus_F', 'T_minus_F')]:
                result.append(sum(all(float(archive['primary', t+' '+f+' '+k]['joint_lower']) > 0
                                      for k in targets) for t in CASES))
            result.append(sum(float(archive['primary', t+' '+f+' P_minus_F']['joint_upper']) < 0
                              for t in CASES))
            self.assertEqual(tuple(result), scores)
        np.testing.assert_allclose(losses(data[0], roots[:1])[:1],
                                   losses(data[0], roots[:1])[1:2], atol=1.e-13, rtol=0.)

    def test_measured_moments(self):
        import numpy as np
        from examples.moment_query import run
        from tools.plot_measured_moments import CELLS, values
        _, archive = read_tables(236, 'measured_moments.csv')
        note = (ROOT/'docs'/'experiments'/'236.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines() if re.match(r'^\|\d+\|', s)]
        self.assertEqual(len(rows), 104)
        seen = set()
        counts = {}
        for i, (p, b, s) in enumerate(CELLS):
            tag = f'p={p} beta={b} sigma={s}'
            methods = 'OO XO OX XX G L E Z'.split()
            self.assertEqual(rows[i], [p, b, s]+[
                f"{float(archive[tag+' lag=all', name]['mean']):.6f}" for name in methods])

            def compare(index, fields):
                row = rows[index]
                self.assertEqual(row[:3], [p, b, s])
                for entry, key in zip(row[3:], fields.split(), strict=True):
                    r = archive['primary', tag+' '+key]
                    self.check_interval(entry, r)
                    seen.add(r['metric'])
                    sign = int(float(r['joint_lower']) > 0.)-int(float(r['joint_upper']) < 0.)
                    counts.setdefault(key, [0, 0, 0])[1-sign] += 1

            compare(i+16, 'OO_minus_XX XO_minus_XX OX_minus_XX')
            compare(i+32, 'OO_minus_XO OO_minus_OX interaction')
            compare(i+48, 'OO_minus_G E_minus_G Z_minus_G')
            if b == '0.5':
                compare(64+(i//4)*2+i % 2, 'L_minus_G G_minus_XX')
            else:
                self.assertEqual(len(set(rows[i][6:9])), 1)
            compare(i+72, 'raw_gain predicted')
            compare(i+88, 'calibration raw_minus_risk')
        self.assertEqual(len(seen), 224)
        self.assertEqual(counts.pop('OO_minus_XO'), [7, 1, 8])
        for key in ('OO_minus_OX', 'interaction'):
            self.assertEqual(counts.pop(key), [0, 0, 16])
        for key in ('calibration', 'raw_minus_risk'):
            self.assertEqual(counts.pop(key), [0, 16, 0])
        for key, score in counts.items():
            self.assertEqual(score, [8 if key in ('L_minus_G', 'G_minus_XX') else 16, 0, 0])
        data = values()
        self.assertTrue((data[1, :, 2] < 0.).all())
        self.assertTrue((data[2, :, 1] > 0.).all())
        memory, code, _, result, loss = run()
        self.assertEqual(sum(x.size for x in (*memory.trace[1:], *memory.moments)), 29)
        self.assertEqual(code.shape, (1, 4))
        self.assertLessEqual(np.linalg.norm(result), 1.+1.e-14)
        self.assertGreaterEqual(loss, 0.)

    def test_repair_cross(self):
        from tools.plot_repair_cross import CASES, values
        rows, records = read_tables(239, 'repair_cross.csv')
        self.assertEqual(len(rows), 100)
        share = values()
        seen = set()
        for i, (p, b, s) in enumerate(CASES):
            tag = f'p={p} beta={b} sigma={s}'

            def check(row, fields):
                self.assertEqual(row[:3], [s, p, b])
                for item, name in zip(row[3:], fields, strict=True):
                    rec = records['primary', tag+' '+name]
                    seen.add(rec['metric'])
                    self.check_interval(item, rec)
                    if name.endswith('_half') and not (name == 'risk_half' and p in ('4', '16') and s == '0.03'):
                        self.assertLess(float(rec['joint_upper']), 0.)
                    else:
                        self.assertGreater(float(rec['joint_lower']), 0.)

            for j, kind in enumerate(('loss_', 'risk_')):
                def mean(mode):
                    return float(records[tag+' lag=all', kind+mode]['mean'])
                self.assertEqual(rows[i+16*j], [s, p, b]+[f'{mean(m):.6f}' for m in 'UNDPXO'])
                frac = (mean('U')-mean('P'))/(mean('U')-mean('X'))
                self.assertAlmostEqual(share[i, 1-j], frac, places=12)
                check(rows[i+32+32*j], [kind+k for k in ('U_minus_P', 'D_minus_P', 'half')])
                check(rows[i+48+32*j], [kind+k for k in ('P_minus_X', 'P_minus_O')])
            if p == '4':
                check(rows[96+i], ['risk_U_minus_N', 'risk_N_minus_P', 'loss_U_minus_N', 'loss_N_minus_P'])
            else:
                self.assertEqual(float(records[tag+' lag=all', 'rank']['mean']), 16.)
        self.assertEqual(len(seen), 176)

    def test_null_routes(self):
        import numpy as np
        from tools.plot_null_routes import CASES, values
        rows, archive = read_tables(243, 'null_routes.csv')
        self.assertEqual(len(rows), 96)
        chart = values()
        checked = set()

        def check(text, tag, name):
            entry = archive['primary', tag+' '+name]
            self.check_interval(text, entry)
            checked.add(entry['metric'])
            return ('+' if float(entry['joint_lower']) > 0 else
                    '-' if float(entry['joint_upper']) < 0 else '?')

        for i, (r, s, t) in enumerate(CASES):
            tag = f'r={r} sigma={s}'
            label = [s, r.replace('-', '−')]
            signs = {'U_E_minus_Z': '??++?+++', 'W_E_minus_Z': '+++++++-'}
            for j, fields in enumerate([('U_E_minus_Z', 'N_E_minus_Z'), ('W_E_minus_Z', 'N_minus_W_change')]):
                row = rows[16+i+8*j]
                self.assertEqual(row[:3], label+['前半' if t == 'early' else '後半'])
                for cell, name in zip(row[3:], fields, strict=True):
                    sign = check(cell, tag+' '+t, name)
                    self.assertEqual(sign, signs.get(name, '++++++++')[i])
                    if name.endswith('minus_Z'):
                        record = archive['primary', tag+' '+t+' '+name]
                        expected = [1000.*float(record[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
                        np.testing.assert_array_equal(chart['UNW'.index(name[0]), i], expected)
            if t != 'early':
                continue
            for j, mode in enumerate('ZELR'):
                idx = 2*i+j
                scope = tag+' '+mode
                losses = [f"{float(archive[scope+' lag=early', m]['mean']):.6f}" for m in 'UNABWXO']
                self.assertEqual(rows[idx], [*label, mode, *losses])
                for group, pairs in enumerate(['UN UA BN', 'UB AN', 'UW NW', 'WX WO']):
                    row = rows[32+16*group+idx]
                    self.assertEqual(row[:3], [*label, mode])
                    for text, pair in zip(row[3:], pairs.split(), strict=True):
                        found = check(text, scope, '_minus_'.join(pair))
                        self.assertEqual(found, '?' if pair == 'AN' and idx == 3 else '+')
                for lag in (1, 8, 14, 20):
                    here = scope+f' lag={lag}'
                    n = min(16, 4+(lag//2 if mode == 'Z' else lag))
                    self.assertEqual(float(archive[here, 'rank']['mean']), n)
                    other = 'r=-0.6 sigma=0.03 '+('Z' if mode == 'Z' else 'E')+f' lag={lag}'
                    self.assertAlmostEqual(float(archive[here, 'null_cost']['mean'])*float(s)**2,
                                           float(archive[other, 'null_cost']['mean'])*.03**2, places=10)
        self.assertEqual(len(checked), 176)

    def test_support_limit(self):
        import numpy as np
        from tools.plot_support_limit import CASES, values
        rows, archive = read_tables(245, 'support_limit.csv')
        self.assertEqual(len(rows), 64)
        chart = values()
        checked = set()
        for i, (r, s, t) in enumerate(CASES):
            tag = f'r={r} sigma={s}'
            label = [s, r.replace('-', '−'), '前半' if t == 'early' else '後半']
            observed = [archive[tag+f' {b} lag={t}', m]['mean'] for b, m in
                        [('zero', 'C'), ('zero', 'N'), ('tiny', 'N'), ('zero', 'W'), ('tiny', 'W')]]
            self.assertEqual(rows[i], label+[f'{float(v):.6f}' for v in observed])
            tests = [('raw_jump', 'jump', 'tiny_minus_skip'),
                     ('tiny_minus_limit_N', 'tiny_minus_limit_C'),
                     ('tiny_minus_limit_W', 'tiny_minus_limit_U')]
            for b in ('weak', 'regular'):
                for choices in ('NC FC WC', 'CX CO UC'):
                    tests.append(tuple(b+' '+'_minus_'.join(c) for c in choices.split()))
            for j, names in enumerate(tests, 1):
                row = rows[j*8+i]
                self.assertEqual(row[:3], label)
                for key, text in zip(names, row[3:], strict=True):
                    record = archive['primary', tag+' '+t+' '+key]
                    checked.add(record['metric'])
                    small = key.startswith('tiny_minus_limit_')
                    scale = 1.e6 if small else 1.
                    triplet = [scale*float(record[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
                    match = re.findall(r'[+-]?\d+\.\d+', text.replace('−', '-'))
                    self.assertEqual(match, [f'{x:+.6f}' for x in triplet])
                    panels = ('jump', 'tiny_minus_limit_N', 'tiny_minus_limit_W')
                    if key in panels:
                        np.testing.assert_array_equal(chart[panels.index(key), i], triplet)
                    if small:
                        self.assertLess(max(map(abs, triplet)), 4.006)
                    else:
                        expected = {'weak F_minus_C': '--------', 'regular F_minus_C': '++--?+--',
                                    'weak W_minus_C': '+---+---', 'regular W_minus_C': '++--++--'}
                        sign = '+' if triplet[1] > 0 else '-' if triplet[2] < 0 else '?'
                        self.assertEqual(sign, expected.get(key, '++++++++')[i])
        self.assertEqual(len(checked), 152)

    def test_query_rounding(self):
        import numpy as np
        from tools.plot_query_rounding import CASES, values
        rows, archive = read_tables(244, 'query_rounding.csv')
        self.assertEqual(len(rows), 40)
        chart = values()
        checked = set()
        for i, (b, s, kind) in enumerate(CASES):
            j = i//2
            tag = f'beta={b} sigma={s}'
            for row in rows[j::4]:
                self.assertEqual(row[:2], [s, b])
            for pos, (family, keys) in enumerate([('loss', 'FBDRPQ'), ('drift', 'BDRPQ'), ('adjust', 'DRP')]):
                expected = [float(archive[tag+' lag=all', family+'_'+key]['mean']) for key in keys]
                self.assertEqual(rows[pos*4+j][2:], [f'{x:.6f}' for x in expected])
            if kind == 'loss':
                data = rows[12+j:28:4]
                pairs = 'BF BD BR BP DP RP BQ DQ PQ QF DF PF'
            else:
                data = rows[28+j::4]
                pairs = 'BD BR BP DP RP BQ DQ PQ'
            for cell, pair in zip([x for row in data for x in row[2:]], pairs.split(), strict=True):
                name = tag+' '+kind+'_'+'_minus_'.join(pair)
                checked.add(name)
                e = archive['primary', name]
                triple = [1000.*float(e[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
                match = re.findall(r'[+-]?\d+\.\d+', cell.replace('−', '-'))
                self.assertEqual(match, [f'{x:+.6f}' for x in triple])
                if pair in ('BD', 'BR', 'BP'):
                    np.testing.assert_array_equal(chart['DRP'.index(pair[1]), i], triple)
                    sign = '+' if triple[1] > 0 else '-' if triple[2] < 0 else '?'
                    self.assertEqual(sign, {'BD': '++++', 'BR': '?-?-', 'BP': '?+?+'}[pair][j])
        self.assertEqual(len(checked), 80)

    def test_residual_rank(self):
        import numpy as np
        from tools.plot_residual_rank import CASES, FIELDS, values
        rows, archive = read_tables(240, 'residual_rank.csv')
        self.assertEqual(len(rows), 92)
        chart = values()
        groups = [('risk', 'T4-T8 A4-A8 A8-X'), ('risk', 'T0-A0 T4-A4 T8-A8'),
                  ('risk', 'U4-A4 U8-A8 O-A8'), ('loss', 'T4-T8 A4-A8 A8-X'),
                  ('loss', 'A0-A2 A2-A4'), ('loss', 'T0-A0 T2-A2 T4-A4'),
                  ('loss', 'T8-A8 U4-A4 U8-A8'), ('loss', 'O-A4 O-A8 O-X'),
                  ('loss', 'Z-A4 Z-A8 keep80')]
        overrides = {'risk_T4_minus_T8': '-+-+-+-+', 'risk_O_minus_A8': '++++-+--',
                     'loss_T4_minus_T8': '-+?+-+-+', 'loss_O_minus_A8': '++++-+--',
                     'loss_O_minus_A4': '++?+----', 'loss_Z_minus_A4': '++++-+--',
                     'loss_Z_minus_A8': '++++-+-+', 'loss_keep80': '-+-+----'}
        seen = set()
        for i, (p, b, s) in enumerate(CASES):
            short = f'p={p} beta={b}'
            tag = short+' sigma='+s

            def fmt(t, k):
                return f"{float(archive[t+' lag=all', k]['mean']):.6f}"

            for j, (kind, names) in enumerate([('loss', 'O X Z T4 T8 A0 A2 A4 A8'),
                                                ('risk', 'O X T4 T8 A4 A8 U4 U8')]):
                expected = [fmt(tag, kind+'_'+a) for a in names.split()]
                self.assertEqual(rows[8*j+i], [s, p, b, *expected])
            if not i % 2:
                row = rows[16+i//2]
                fields = ('lost4', 'trace_limit4', 'lost8', 'trace_limit8')
                self.assertEqual(row[:-1], ['0.995', b, p, *[fmt(short, k) for k in fields]])
                rec = archive['primary', short+' lost4_minus_lost8']
                self.check_interval(row[-1], rec)
                self.assertGreater(float(rec['joint_lower']), 0.)
                seen.add(rec['metric'])
            for j, (kind, keys) in enumerate(groups):
                row = rows[20+8*j+i]
                self.assertEqual(row[:3], [s, p, b])
                for text, name in zip(row[3:], keys.split(), strict=True):
                    field = kind+'_'+name.replace('-', '_minus_')
                    rec = archive['primary', tag+' '+field]
                    self.check_interval(text, rec)
                    seen.add(rec['metric'])
                    sign = '+' if float(rec['joint_lower']) > 0 else '-' if float(rec['joint_upper']) < 0 else '?'
                    self.assertEqual(sign, overrides.get(field, '++++++++')[i])
                    if field in FIELDS:
                        vals = [1000.*float(rec[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
                        np.testing.assert_array_equal(chart[FIELDS.index(field), i], vals)
        self.assertEqual(len(seen), 212)

    def test_storage_precision(self):
        import numpy as np
        from tools.plot_storage_precision import CASES, FIELDS, values
        rows, records = read_tables(238, 'storage_precision.csv')
        self.assertEqual(len(rows), 72)
        fig = values()
        fields = ('N_minus_K', 'D_minus_B', 'D_minus_C', 'X_minus_K', 'S_minus_K',
                  'B_minus_K', 'X_minus_J', 'interaction', 'B_minus_C', 'dB_minus_dC')
        signs = []
        for i, (p, b, s) in enumerate(CASES):
            tag = f'p={p} beta={b} sigma={s}'
            table = rows[i::12]
            for r in table:
                self.assertEqual(r[:3], [s, p, b])
            for r, names in [(table[0], 'NKJXDSBC'), (table[-1], ['dX', 'dB', 'dC', 'limited'])]:
                self.assertEqual(r[3:], [f"{float(records[tag+' lag=all', k]['mean']):.6f}" for k in names])
            signs.append([])
            for item, name in zip([v for r in table[1:5] for v in r[3:]], fields, strict=True):
                entry = records['primary', tag+' '+name]
                values_scaled = {k: 1000.*float(entry[k]) for k in ('mean', 'joint_lower', 'joint_upper')}
                self.check_interval(item, values_scaled)
                lo, hi = values_scaled['joint_lower'], values_scaled['joint_upper']
                signs[-1].append(int(lo > 0.)-int(hi < 0.))
                if name in FIELDS:
                    np.testing.assert_array_equal(fig[FIELDS.index(name), i], list(values_scaled.values()))
        for part, total in [(signs, [12, 12, 12, 6, 0, 5, 5, 0, -10, -11]),
                            (signs[4:8], [4, 4, 4, 3, 0, 3, 3, 0, -4, -4])]:
            np.testing.assert_array_equal(np.sum(part, axis=0), total)
            np.testing.assert_array_equal(np.sum(np.abs(part), axis=0), np.abs(total))

    def test_dated_rank(self):
        import numpy as np
        from tools.plot_dated_rank import CASES, PANELS, values
        rows, archive = read_tables(242, 'dated_rank.csv')
        self.assertEqual(len(rows), 68)
        chart = values()
        checked = set()
        for i, (a, r, rank) in enumerate(CASES):
            tag = f'a={a} r={r}'
            for panel, (group, m) in enumerate(PANELS):
                rec = archive['primary', f'{tag} {group} {m}{rank}_minus_P{rank}']
                triplet = [1000.*float(rec[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
                np.testing.assert_array_equal(chart[panel, i], triplet)
            if rank == '8':
                continue
            current = rows[i//2::4]
            for row in current:
                self.assertEqual(row[:2], [a, r.replace('-', '−')])
            for row, modes in zip(current[:2], ('H T P H4 T4 P4', 'H8 T8 P8 S F'), strict=True):
                means = [float(archive[tag+' '+m, 'matched']['mean']) for m in modes.split()]
                self.assertEqual(row[2:], [f'{x:.6f}' for x in means])
            fields = [('matched', p) for p in ('H-P T-P', 'H4-P4 T4-P4', 'H8-P8 T8-P8',
                      'P4-P8 P8-P', 'P8-S S-F P8-F', 'H-P8 T-P8', 'H-S T-S', 'H-F T-F')]
            fields.extend([('retain', 'H_P8 T_P8'), ('retain', 'H_S T_S'),
                           ('uniform', 'T-P T4-P4'), ('uniform', 'T8-P8 T8-S')])
            fields.extend((m, 'T8-P8 P8-S S-F') for m in ('new', 'prefix', 'later'))
            for row, (m, names) in zip(current[2:], fields, strict=True):
                for txt, pair in zip(row[2:], names.split(), strict=True):
                    name = tag+' '+m+' '+pair.replace('-', '_minus_')
                    checked.add(name)
                    entry = archive['primary', name]
                    vals = [1000.*float(entry[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
                    printed = re.findall(r'[+-]?\d+\.\d+', txt.replace('−', '-'))
                    self.assertEqual(printed, [f'{x:+.6f}' for x in vals])
                    if m in ('new', 'prefix', 'later') and pair != 'T8-P8':
                        continue
                    negative = (m in ('uniform', 'later') or
                                (m == 'matched' and pair in ('P8-P', 'P8-S', 'S-F', 'P8-F')))
                    self.assertTrue(vals[2] < 0. if negative else vals[1] > 0.)
        self.assertEqual(len(checked), 136)

    def test_compression_time(self):
        import numpy as np
        from tools.plot_compression_time import CASES, FIELDS, values
        rows, archive = read_tables(248, 'compression_time.csv')
        self.assertEqual(len(rows), 52)
        chart = values()
        groups = [('matched', 'BBB-AAA AAB-AAA BBA-AAA', ('----', '++--', '--?-')),
                  ('matched', 'BBB-BBA BBB-AAB', ('----', '----')),
                  ('matched', 'BBB-AAX BBX-AAX', ('+-++', '----')),
                  ('matched', 'first middle last', ('--+-', '----', '----')),
                  ('matched', 'last_minus_rest middle_minus_first', ('++-+', '----')),
                  ('AA', 'local tilt cross', ('++++', '----', '++++')),
                  ('BB', 'local tilt cross', ('++++', '----', '--++')),
                  ('uniform', 'BBB-AAA AAB-AAA BBA-AAA', ('++--', '++--', '+++-')),
                  ('uniform', 'BBB-BBA BBB-AAB', ('?+--', '?++-')),
                  ('uniform', 'first middle last', ('--++', '++--', '++--')),
                  ('uniform', 'last_minus_rest middle_minus_first', ('?--?', '++--'))]
        checked = set()
        for i, (a, r, query) in enumerate(CASES):
            tag = f'a={a} r={r}'
            for j, phase in enumerate(FIELDS):
                rec = archive['primary', tag+' '+query+' '+phase]
                np.testing.assert_array_equal(chart[j, i], [1000.*float(rec[k]) for k in
                                                            ('mean', 'joint_lower', 'joint_upper')])
            if query != 'matched':
                continue
            k = i//2
            current = rows[k::4]
            for row in current:
                self.assertEqual(row[:2], [a, r.replace('-', '−')])
            for row, labels in zip(current[:2], ('AAA AAB AAX ABA ABB ABX', 'BAA BAB BAX BBA BBB BBX'),
                                   strict=True):
                means = [float(archive[tag+' '+m, 'matched']['mean']) for m in labels.split()]
                self.assertEqual(row[2:], [f'{x:.6f}' for x in means])
            for row, (group, names, signs) in zip(current[2:], groups, strict=True):
                for printed, key, sign in zip(row[2:], names.split(), signs, strict=True):
                    name = tag+' '+group+' '+key.replace('-', '_minus_')
                    checked.add(name)
                    rec = archive['primary', name]
                    x, lo, hi = [1000.*float(rec[f]) for f in ('mean', 'joint_lower', 'joint_upper')]
                    self.assertEqual(printed, f'{x:+.6f} [{lo:+.6f}, {hi:+.6f}]'.replace('-', '−'))
                    self.assertEqual('+' if lo > 0. else '-' if hi < 0. else '?', sign[k])
        self.assertEqual(len(checked), 112)

    def test_joint_terminal(self):
        from collections import Counter
        from itertools import product
        import numpy as np
        from tools.plot_joint_terminal import CASES, FIELDS, LEVELS, values
        rows, archive = read_tables(250, 'joint_terminal.csv')
        data = values()
        self.assertEqual(len(rows), 8+16*5+4+8+24)
        self.assertEqual(len(archive), 264+1096)
        self.assertEqual(data.shape, (2, 3, 8, 3))
        checked = set()
        signs = Counter()

        def check(row, prefix, base, fields):
            for text, field in zip(row[len(prefix):], fields, strict=True):
                name = base+' '+field
                self.assertNotIn(name, checked)
                checked.add(name)
                rec = archive['primary', name]
                x, lo, hi = [float(rec[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
                expected = f'{1000*x:+.6f} [{1000*lo:+.6f}, {1000*hi:+.6f}]'
                self.assertEqual(text, expected.replace('-', '−'))
                sign = '+' if lo > 1.e-9 else '-' if hi < -1.e-9 else '?'
                signs[field, sign] += 1
            self.assertEqual(row[:len(prefix)], [x.replace('-', '−') for x in prefix])

        groups = ('R_minus_O O_minus_W S_minus_T', 'S_minus_J T_minus_J interaction',
                  'S_minus_C C_minus_J over80', 'new_C_minus_J past_C_minus_J response_minus_one',
                  'V_minus_S V_minus_J')
        for i, (a, r, history) in enumerate(CASES):
            base = f'a={a} r={r} {history}'
            check(rows[i], [a, r, history], base, ['R_minus_W'])
            for h, sigma in enumerate(LEVELS):
                for j, fields in enumerate(groups):
                    level = '0.00' if j == 4 and not h else sigma
                    check(rows[8+j*16+2*i+h], [a, r, history, level],
                          base+' sigma='+level, fields.split())
                for k, field in enumerate(FIELDS):
                    record = archive['primary', base+' sigma='+sigma+' '+field]
                    np.testing.assert_array_equal(data[h, k, i], [1000.*float(record[f]) for f in
                                                                 ('mean', 'joint_lower', 'joint_upper')])
            for h, sigma in enumerate(('0.00', *LEVELS)):
                label = base+' sigma='+sigma
                row = rows[100+3*i+h]
                expected = [f"{float(archive[label+' J', key]['mean']):.6f}"
                            for key in ('gate', 'response', 'length2')]
                counts = [str(round(4096*float(archive[label, k]['mean'])))
                          for k in ('J_above', 'C_full', 'J_open')]
                self.assertEqual(row, [a, r.replace('-', '−'), history, sigma, *expected, *counts])
        for i, (a, r) in enumerate(product(('0.93', '0.99'), ('-0.6', '+0.6'))):
            for h, sigma in enumerate(('0.00', *LEVELS)):
                k = 88+i if h == 0 else 92+2*i+h-1
                fields = [m+'_A_minus_B' for m in ('RW' if not h else 'OCJ')]
                check(rows[k], [a, r, sigma], f'a={a} r={r} sigma={sigma}', fields)
        self.assertEqual(checked, {m for s, m in archive if s == 'primary'})
        for k in ('R_minus_O', 'S_minus_J', 'T_minus_J', 'S_minus_C', 'C_minus_J',
                  'new_C_minus_J', 'response_minus_one', 'V_minus_S', 'V_minus_J'):
            self.assertEqual(signs[k, '+'], 16)
        for k in ('interaction', 'past_C_minus_J'):
            self.assertEqual(signs[k, '-'], 16)
        self.assertEqual(signs['S_minus_T', '+'], 13)
        self.assertEqual(signs['S_minus_T', '-'], 3)
        self.assertEqual(signs['over80', '+'], 10)
        self.assertEqual(signs['O_minus_W', '-'], 11)
        self.assertEqual(signs['O_minus_W', '?'], 1)
        for k in ('J_A_minus_B', 'C_A_minus_B', 'O_A_minus_B', 'R_minus_W'):
            self.assertEqual(signs[k, '+'], 8)
        for k in ('R_A_minus_B', 'W_A_minus_B'):
            self.assertEqual(signs[k, '+'], 4)
        note = (ROOT/'docs'/'experiments'/'250.md').read_text()
        for mode in 'ROWSTCJ':
            label = 'a=0.93 r=-0.6 A sigma=1.00 '+mode
            means = [f"{float(archive[label, key]['mean']):.6f}"
                     for key in ('loss', 'new', 'past', 'gate', 'response', 'length2')]
            self.assertIn('|'+mode+'|'+'|'.join(means)+'|', note)

    def test_noise_regret(self):
        import numpy as np
        from tools.plot_noise_regret import CASES, FIELDS, LEVELS, values
        _, data = read_tables(251, 'noise_regret.csv')
        note = (ROOT/'docs'/'experiments'/'251.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines()
                if s.startswith(('|0.', '|1.00|', '|2.00|'))]
        self.assertEqual(len(rows), 129)
        self.assertEqual(len(data), 188+572)
        plot = values()
        self.assertEqual(plot.shape, (4, 5, 4, 3))
        checked = set()

        def verify(name, text):
            rec = data['primary', name]
            self.assertNotIn(name, checked)
            checked.add(name)
            x, lo, hi = [1000.*float(rec[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
            self.assertEqual(text, f'{x:+.8f} [{lo:+.8f}, {hi:+.8f}]'.replace('-', '−'))
            return [x, lo, hi]
        groups = (('S_minus_N', 'T_minus_N'), ('S_minus_H', 'T_minus_H'),
                  ('N_minus_H', 'over80'), ('V_minus_N', 'E_minus_N', 'N_minus_C'))
        for h, level in enumerate(LEVELS):
            desc = 'sigma='+level
            means = [f"{float(data[desc, k]['mean']):.8f}" for k in ('row', 'matrix')]
            freq = [f"{100.*float(data[desc, k]['mean']):.5f}" for k in ('below', 'above')]
            self.assertEqual(rows[40+h], [level, f'{float(level)**2:.2f}', *means, *freq])
            for i, (a, r) in enumerate(CASES):
                base = f'a={a} r={r} sigma={level}'
                prefix = [a, r.replace('-', '−'), level]
                idx = h*4+i
                for start, modes in ((0, 'STJVME'), (20, 'JNCH')):
                    expected = [f"{float(data[base+' '+m, 'loss']['mean']):.8f}" for m in modes]
                    self.assertEqual(rows[start+idx], prefix+expected)
                for j, fields in enumerate(groups):
                    row = rows[45+20*j+idx]
                    self.assertEqual(row[:3], prefix)
                    for printed, name in zip(row[3:], fields, strict=True):
                        triple = verify(base+' '+name, printed)
                        if name in FIELDS:
                            np.testing.assert_array_equal(plot[FIELDS.index(name), h, i], triple)
        for i, (a, r) in enumerate(CASES):
            label = f'a={a} r={r}'
            row = rows[125+i]
            means = [f"{float(data[label+' '+m, 'worst']['mean']):.8f}" for m in 'VME']
            self.assertEqual(row[:5], [a, r.replace('-', '−'), *means])
            for text, m in zip(row[5:], 'VM', strict=True):
                verify(label+' worst_'+m+'_minus_E', text)
        self.assertEqual(checked, {m for s, m in data if s == 'primary'})
        for name, expected in {
            'S_minus_N': ('----', '++++', '++++', '++++', '++++'),
            'T_minus_N': ('-+-+', '+-+-', '+-+-', '+-+-', '--+-'),
            'S_minus_H': ('-+?+', '++++', '++++', '++++', '++++'),
            'T_minus_H': ('-+?+', '++++', '++++', '++++', '++++'),
            'N_minus_H': ('++++',)*5, 'over80': ('++++',)*5,
            'V_minus_N': ('++++', '----', '++++', '++++', '++++'),
            'E_minus_N': ('++++', '++++', '----', '++++', '++++'),
            'N_minus_C': ('----', '++++', '????', '++++', '----'),
        }.items():
            for level, outcomes in zip(LEVELS, expected, strict=True):
                for (a, r), outcome in zip(CASES, outcomes, strict=True):
                    rec = data['primary', f'a={a} r={r} sigma={level} {name}']
                    lo, hi = float(rec['joint_lower']), float(rec['joint_upper'])
                    self.assertEqual('+' if lo > 1.e-9 else '-' if hi < -1.e-9 else '?', outcome,
                                     rec['metric'])

    def test_pair_rounding(self):
        import numpy as np
        from tools.plot_pair_rounding import CASES, FIELDS, values
        rows, archive = read_tables(249, 'pair_rounding.csv')
        self.assertEqual(len(rows), 36)
        self.assertEqual(len(archive), 64+220)
        chart = values()
        checked = set()
        groups = [('loss', ('BD', 'DG', 'DT')), ('loss', ('GT', 'retain', 'BT')),
                  ('loss', ('GF', 'TF', 'TC')), ('drift', ('BD', 'DG', 'DT')),
                  ('drift', ('GT', 'retain', 'BT'))]
        for i, (b, s, kind) in enumerate(CASES):
            j = i//2
            base = f'beta={b} sigma={s}'
            for row in rows[j::4]:
                self.assertEqual(row[:2], [s, b])
            for k, field in enumerate(FIELDS):
                rec = archive['primary', f'{base} {kind}_{field}']
                np.testing.assert_array_equal(chart[k, i], [1000.*float(rec[key]) for key in
                                                            ('mean', 'joint_lower', 'joint_upper')])
            if kind != 'loss':
                continue
            for k, (metric, keys) in enumerate((('loss', 'FBDGTC'), ('drift', 'BDGT'))):
                places = 9 if not k else 6
                expected = [float(archive[base+' lag=all', metric+'_'+m]['mean']) for m in keys]
                self.assertEqual(rows[j+4*k][2:], [f'{x:.{places}f}' for x in expected])
            names = ('G_two', 'T_two', 'different', 'blocked', 'elsewhere')
            rates = [float(archive[base+' writes', m]['mean']) for m in names]
            self.assertEqual(rows[j+28][2:], [f'{100*x:.4f}' for x in rates])
            self.assertAlmostEqual(rates[2], rates[3]+rates[4], places=12)
            for k, (metric, contrasts) in enumerate(groups+[('', ('gap',))]):
                index = j+(8+4*k if k < 5 else 32)
                for entry, pair in zip(rows[index][2:], contrasts, strict=True):
                    suffix = 'blocked_minus_elsewhere' if pair == 'gap' else metric+'_'+(
                        'retain' if pair == 'retain' else '_minus_'.join(pair))
                    field = base+' '+suffix
                    checked.add(field)
                    rec = archive['primary', field]
                    x, lo, hi = [1000.*float(rec[key]) for key in ('mean', 'joint_lower', 'joint_upper')]
                    self.assertEqual(entry, f'{x:+.6f} [{lo:+.6f}, {hi:+.6f}]'.replace('-', '−'))
                    expected = {'BD': '++?+', 'DG': '?+?+', 'DT': '?+?+', 'GT': '????',
                                'GF': '?+?+', 'TF': '++??', 'TC': '++++', 'BT': '++?+',
                                'retain': '????', 'gap': '----'}
                    self.assertEqual('+' if lo > 0 else '-' if hi < 0 else '?', expected[pair][j])
        self.assertEqual(checked, {m for s, m in archive if s == 'primary'})

    def test_signed_calibration(self):
        from tools.plot_signed_calibration import CASES, values
        rows, data = read_tables(252, 'signed_calibration.csv')
        self.assertEqual(len(rows), 52)
        self.assertEqual(len(data), 332)
        label = lambda a, r, s: f'a={a} r={r} sigma={s}'

        def interval(cell, metric):
            rec = data['primary', metric]
            numbers = [1000.*float(rec[f]) for f in ('mean', 'joint_lower', 'joint_upper')]
            expected = '{:+.6f} [{:+.6f}, {:+.6f}]'.format(*numbers).replace('-', '−')
            self.assertEqual(cell, expected)

        chart = values()
        self.assertEqual(chart.shape, (5, 8, 3))
        for i, case in enumerate(CASES):
            tag = label(*case)
            for j, name in enumerate(('T_minus_D', 'H_minus_T', 'T_minus_B', 'T_minus_M', 'T_minus_P')):
                record = data['primary', tag+' '+name]
                x, lo, hi = [1000.*float(record[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
                self.assertEqual(chart[j, i].tolist(), [-x, -hi, -lo] if j == 1 else [x, lo, hi])
            for j, modes in enumerate(('JTDHB', 'AMPE')):
                line = rows[8*j+i]
                self.assertEqual(line[:3], [k.replace('-', '−') for k in case])
                self.assertEqual(line[3:], [format(float(data[tag+' '+m, 'loss']['mean']), '.6f')
                                            for m in modes])
            blocks = (('T_minus_D', 'H_minus_T', 'H_minus_B'),
                      ('T_minus_B', 'over80', 'B_minus_D'),
                      ('H_minus_A', 'A_minus_B', 'H_minus_M'),
                      ('M_minus_P', 'T_minus_M', 'T_minus_P'))
            for j, names in enumerate(blocks):
                line = rows[(j+2)*8+i]
                self.assertEqual(line[:3], [k.replace('-', '−') for k in case])
                for cell, name in zip(line[3:], names, strict=True):
                    interval(cell, tag+' '+name)
        for (a, r, _), line in zip(CASES[::2], rows[-4:], strict=True):
            self.assertEqual(line[:2], [a, r.replace('-', '−')])
            interval(line[2], f'a={a} r={r} low_E_minus_D')
            interval(line[3], f'a={a} r={r} high_H_minus_E')
        text = (ROOT/'docs'/'experiments'/'252.md').read_text()
        for m in 'DHBAMP':
            stats = [format(float(data[m, k]['mean']), '.8f') for k in ('estimate_ratio', 'ratio_mse')]
            self.assertIn('|'+m+'|'+'|'.join(stats)+'|', text)
        for m in 'JTDHBAMPE':
            tag = 'a=0.93 r=+0.6 sigma=1.00 '+m
            fields = [format(float(data[tag, k]['mean']), '.6f') for k in ('loss', 'gate', 'response')]
            self.assertIn('|'+m+'|'+'|'.join(fields)+'|', text)

        for metric in ('T_minus_D', 'H_minus_T', 'H_minus_B', 'H_minus_A', 'A_minus_B',
                       'T_minus_B', 'B_minus_D', 'H_minus_M', 'M_minus_P', 'T_minus_P',
                       'T_minus_M', 'over80'):
            for case in CASES:
                rec = data['primary', label(*case)+' '+metric]
                if metric == 'T_minus_M' and case[1] == '+0.6':
                    self.assertLess(float(rec['joint_upper']), -1.e-9)
                else:
                    self.assertGreater(float(rec['joint_lower']), 1.e-9)
        for a, r, _ in CASES[::2]:
            for metric in ('low_E_minus_D', 'high_H_minus_E'):
                rec = data['primary', f'a={a} r={r} '+metric]
                self.assertGreater(float(rec['joint_lower']), 1.e-9)

    def test_noise_partition(self):
        from tools.plot_noise_partition import CASES, LEVELS, values
        rows, data = read_tables(253, 'noise_partition.csv')
        self.assertEqual(len(rows), 116)
        self.assertEqual(len(data), 1064)
        n = int(data['a=0.93 r=-0.6', 'crossing']['seeds'])

        def fmt(value):
            return format(value, '.6f').replace('-', '−')

        def avg(tag, key):
            return float(data[tag, key]['mean'])

        def count(tag, key):
            return f'{round(n*avg(tag, key)):,}'

        def interval(cell, key, multiplier=1000.):
            rec = data['primary', key]
            numbers = [multiplier*float(rec[f]) for f in ('mean', 'joint_lower', 'joint_upper')]
            expected = '{:+.6f} [{:+.6f}, {:+.6f}]'.format(*numbers).replace('-', '−')
            self.assertEqual(cell, expected)
            return numbers

        chart = values()
        self.assertEqual(chart.shape, (3, 4, 5, 3))
        for i, (a, r) in enumerate(CASES):
            case = f'a={a} r={r}'
            prefix = [a, r.replace('-', '−')]
            checks = ('in_range', 'uncertified', 'disagreements', 'nonpositive')
            self.assertEqual(rows[20+i], [*prefix, fmt(avg(case, 'prediction_dot')),
                                          fmt(avg(case, 'crossing')), *(count(case, k) for k in checks)])
            self.assertEqual(rows[24+i][:2], prefix)
            for index, name in enumerate(('half', 'one')):
                interval(rows[24+i][2+index], case+' crossing_minus_'+name, 1.)
            worst = [fmt(avg(case+' '+m, 'worst')) for m in 'RWM']
            self.assertEqual(rows[108+i], [*prefix, fmt(avg(case, 'supporting')),
                                           *worst, fmt(avg(case, 'minimum_worst'))])
            self.assertEqual(rows[112+i][:2], prefix)
            for j, m in enumerate('RWM'):
                interval(rows[112+i][2+j], case+' worst_'+m+'_minus_E')
            for j, w in enumerate(LEVELS):
                tag = case+' w='+w
                k = i*5+j
                for offset in (0, 28, 48, 68, 88):
                    self.assertEqual(rows[offset+k][:3], [*prefix, w])
                self.assertEqual(rows[k][3:6], [fmt(avg(tag+' J', 'response')),
                                                count(tag+' J', 'above'), fmt(avg(tag+' J', 'gate'))])
                response = interval(rows[k][6], tag+' response_minus_one', 1.)
                self.assertEqual(chart[0, i, j].tolist(), [1.+x for x in response])
                self.assertEqual(rows[28+k][3:], [fmt(avg(tag+' '+m, 'loss')) for m in 'JCTRWME'])
                for index, field in enumerate(('loss', 'latest', 'past')):
                    cost = interval(rows[48+k][3+index], tag+' '+field+'_C_minus_J')
                    if not index:
                        self.assertEqual(cost, chart[1, i, j].tolist())
                seq = rows[68+k][3:]
                versus_read = interval(seq[0], tag+' T_minus_J')
                if j:
                    versus_read = interval(seq[1], tag+' T_minus_R')
                else:
                    self.assertEqual(seq[1], '同左')
                self.assertEqual(versus_read, chart[2, i, j].tolist())
                interval(seq[2], tag+' T_minus_E')
                interval(rows[88+k][3], tag+' R_minus_W')

        def direction(tag, metric):
            rec = data['primary', tag+' '+metric]
            return (1 if float(rec['joint_lower']) > 1.e-9 else
                    -1 if float(rec['joint_upper']) < -1.e-9 else 0)

        crossings = 0
        for a, r in CASES:
            case = f'a={a} r={r}'
            crossings += round(n*avg(case, 'in_range'))
            for field in ('uncertified', 'disagreements', 'nonpositive'):
                self.assertEqual(avg(case, field), 0.)
            for m in 'RWM':
                self.assertEqual(direction(case, 'worst_'+m+'_minus_E'), 1)
            for j, w in enumerate(LEVELS):
                tag = case+' w='+w
                above = r == '-0.6' or j < 2
                self.assertEqual(direction(tag, 'response_minus_one'), 1 if above else -1)
                self.assertEqual(direction(tag, 'loss_C_minus_J'), int(above))
                self.assertEqual(direction(tag, 'latest_C_minus_J'), int(above))
                self.assertEqual(direction(tag, 'past_C_minus_J'), -int(above))
                self.assertEqual(direction(tag, 'T_minus_J'), 1)
                if j:
                    self.assertEqual(direction(tag, 'T_minus_R'), 1 if j == 1 and r == '-0.6' else -1)
                self.assertEqual(direction(tag, 'R_minus_W'), -1 if j < 2 else 1)
                self.assertEqual(direction(tag, 'T_minus_E'),
                                 1 if (r == '-0.6' and j < 4) or j == 2 else -1)
        self.assertEqual(crossings, 8247)

    def test_probe_design(self):
        from tools.plot_probe_design import CASES, FIELDS, values
        rows, data = read_tables(254, 'probe_design.csv')
        self.assertEqual(len(rows), 48)
        self.assertEqual(len(data), 772)
        note = (ROOT/'docs'/'experiments'/'254.md').read_text()
        chart = values()
        self.assertEqual(chart.shape, (3, 8, 3))
        self.assertEqual(FIELDS, ('pair_M_minus_U', 'H B_minus_U', 'P B_minus_U'))
        blocks = [('pair_M_minus_U', 'pair_B_minus_M', 'interaction')]
        blocks += [tuple(g+' '+m+'_minus_U' for m in 'SBT') for g in 'LHPN']
        blocks += [('L T_minus_J', 'H T_minus_J')]
        checked = set()
        for i, (a, r, s) in enumerate(CASES):
            tag = f'a={a} r={r} sigma={s} '
            for j, names in enumerate(blocks):
                row = rows[j*8+i]
                self.assertEqual(row[:3], [a, r.replace('-', '−'), s])
                for cell, key in zip(row[3:], names, strict=True):
                    rec = data['primary', tag+key]
                    checked.add(tag+key)
                    x = [1000.*float(rec[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
                    self.assertEqual(cell, '{:+.6f} [{:+.6f}, {:+.6f}]'.format(*x).replace('-', '−'))
                    if key in FIELDS:
                        self.assertEqual(chart[FIELDS.index(key), i].tolist(), x)
        self.assertEqual(checked, {key for scope, key in data if scope == 'primary'})
        self.assertEqual(len(checked), 136)
        for g in 'LHPN':
            for m in 'SBU':
                stats = [format(float(data[g+' '+m, k]['mean']), '.8f')
                         for k in ('write', 'read', 'negative', 'write_mse', 'read_mse')]
                self.assertIn('|'+g+'|'+m+'|'+'|'.join(stats)+'|', note)
            for m in 'JTMSBU':
                tag = 'a=0.93 r=+0.6 sigma=1.00 '+g+' '+m
                stats = [format(float(data[tag, k]['mean']), '.6f') for k in ('loss', 'gate', 'response')]
                self.assertIn('|'+g+'|'+m+'|'+'|'.join(stats)+'|', note)

        signs = {'pair_B_minus_M': '++++++++', 'pair_M_minus_U': '++++++++',
                 'interaction': '++++++++', 'L B_minus_U': '????????', 'H B_minus_U': '++++++++',
                 'P B_minus_U': '--------', 'N B_minus_U': '????????', 'L T_minus_U': '+++?+++-'}
        for g in 'LHPN':
            signs[g+' S_minus_U'] = '????????' if g == 'N' else '++++++++'
            if g in 'LH':
                signs[g+' T_minus_J'] = '++++++++'
            if g != 'L':
                signs[g+' T_minus_U'] = '++--++--'
        for key, expected in signs.items():
            for sign, (a, r, s) in zip(expected, CASES, strict=True):
                rec = data['primary', f'a={a} r={r} sigma={s} '+key]
                actual = ('+' if float(rec['joint_lower']) > 1.e-9 else
                          '-' if float(rec['joint_upper']) < -1.e-9 else '?')
                self.assertEqual(actual, sign)

    def test_read_schedule(self):
        from examples.layout_variance import variances
        from probe_design import GROUPS
        from tools.plot_read_schedule import CASES, FIELDS, values
        rows, data = read_tables(255, 'read_schedule.csv')
        self.assertEqual(len(rows), 40)
        self.assertEqual(len(data), 968)
        note = (ROOT/'docs'/'experiments'/'255.md').read_text()
        chart = values()
        self.assertEqual(chart.shape, (3, 16, 3))
        self.assertEqual(FIELDS, ('Fo_minus_Uo', 'Fw_minus_Uw', 'F_minus_U'))
        checked = set()

        def interval(key):
            checked.add(key)
            rec = data['primary', key]
            return [1.e6*float(rec[k]) for k in ('mean', 'joint_lower', 'joint_upper')]

        def fmt(numbers):
            return '{:+.4f} [{:+.4f}, {:+.4f}]'.format(*numbers).replace('-', '−')

        for i, (a, r, s) in enumerate(CASES):
            prefix = [a, r.replace('-', '−'), s]
            tag = f'a={a} r={r} sigma={s} '
            for j, g in enumerate('LHPN'):
                row = rows[j*8+i]
                self.assertEqual(row[:3], prefix)
                for k, (key, cell) in enumerate(zip(FIELDS, row[3:], strict=True)):
                    if k == 0 and g == 'L':
                        self.assertEqual(cell, '同分布')
                        continue
                    group = 'H' if k == 0 and g == 'P' else g
                    numbers = interval(tag+group+' '+key)
                    self.assertEqual(cell, fmt(numbers) if g == group else 'H と同じ')
                    if g in 'HP':
                        self.assertEqual(chart[k, (j-1)*8+i].tolist(), numbers)
            row = rows[32+i]
            self.assertEqual(row[:3], prefix)
            self.assertEqual(row[3:], [fmt(interval(tag+g+' D_minus_F')) for g in 'LHP'])
        self.assertEqual(checked, {key for scope, key in data if scope == 'primary'})
        self.assertEqual(len(checked), 104)
        for g in 'LHPN':
            for m in 'UFD':
                stats = []
                fields = ('raw_write_mse', 'read_mse', 'raw_total_mse')
                for k, v in zip(fields, variances(m, GROUPS[g]), strict=True):
                    stats += [f'{v:.8f}', format(float(data[g+' '+m, k]['mean']), '.8f')]
                stats.append(format(float(data[g+' '+m, 'negative']['mean']), '.8f'))
                self.assertIn('|'+g+'|'+m+'|'+'|'.join(stats)+'|', note)
        for g in 'HP':
            for m in ('J', 'U', 'F', 'D', 'Uw', 'Fw', 'Uo', 'Fo'):
                tag = 'a=0.93 r=+0.6 sigma=1.00 '+g+' '+m
                stats = [format(float(data[tag, k]['mean']), '.8f') for k in ('loss', 'gate', 'response')]
                self.assertIn('|'+g+'|'+m+'|'+'|'.join(stats)+'|', note)

        for a, r, s in CASES:
            tag = f'a={a} r={r} sigma={s} '
            for group in 'LHPN':
                signs = {'F_minus_U': 1, 'Fw_minus_Uw': 1}
                if group in 'HN':
                    signs['Fo_minus_Uo'] = -1 if group == 'H' else 1
                if group in 'LH':
                    signs['D_minus_F'] = 0
                elif group == 'P':
                    signs['D_minus_F'] = -1 if (r, s) == ('-0.6', '0.50') else 1
                for field, sign in signs.items():
                    rec = data['primary', tag+group+' '+field]
                    actual = (1 if float(rec['joint_lower']) > 1.e-9 else
                              -1 if float(rec['joint_upper']) < -1.e-9 else 0)
                    self.assertEqual(actual, sign)

    def test_crossed_estimates(self):
        from tools.plot_crossed_estimates import CASES, FIELDS, values
        rows, data = read_tables(256, 'crossed_estimates.csv')
        note = (ROOT/'docs'/'experiments'/'256.md').read_text()
        self.assertEqual(len(rows), 64)
        self.assertEqual(len(data), 439)
        chart = values()
        self.assertEqual(chart.shape, (3, 8, 3))
        self.assertEqual(FIELDS, ('C_adjusted', 'X_adjusted', 'I_adjusted'))
        groups = (FIELDS, ('K_adjusted', 'X_minus_K_adjusted'), (),
                  ('C_remainder', 'X_remainder', 'K_remainder'), ('I_remainder',),
                  ('CF_minus_CU', 'CD_minus_CU'), ('C', 'X', 'I'), ('K', 'X_minus_K'))
        checked = set()

        def mean(scope, name):
            return float(data[scope, name]['mean'])

        for i, (a, r, s) in enumerate(CASES):
            prefix = [a, r.replace('-', '−'), s]
            tag = f'a={a} r={r} sigma={s}'
            for j, fields in enumerate(groups):
                row = rows[8*j+i]
                self.assertEqual(row[:3], prefix)
                if not fields:
                    self.assertEqual(row[3:5], [f"{mean(tag, 'Gww'):.5f}", f"{2*mean(tag, 'Gwo'):.5f}"])
                    predictions = [f"{1.e6*mean(tag, k+'_prediction'):+.4f}".replace('-', '−')
                                   for k in 'CXI']
                    self.assertEqual(row[5:8], predictions)
                    self.assertEqual(row[8], f"{mean(tag, 'negative_C_prediction'):.2%}")
                    self.assertEqual(mean(tag, 'X_prediction'), mean(tag, 'K_prediction'))
                    continue
                for k, (field, cell) in enumerate(zip(fields, row[3:], strict=True)):
                    key = tag+' '+field
                    checked.add(key)
                    rec = data['primary', key]
                    num = [1.e6*float(rec[f]) for f in ('mean', 'joint_lower', 'joint_upper')]
                    self.assertEqual(cell, '{:+.4f} [{:+.4f}, {:+.4f}]'.format(*num).replace('-', '−'))
                    if j == 0:
                        self.assertEqual(chart[k, i].tolist(), num)
            for field in 'CXKI':
                raw = mean('primary', tag+' '+field)
                residual = mean('primary', tag+' '+field+'_remainder')
                adjusted = mean('primary', tag+' '+field+'_adjusted')
                self.assertAlmostEqual(raw-mean(tag, field+'_local'), residual, places=13)
                self.assertAlmostEqual(residual+mean(tag, field+'_prediction'), adjusted, places=13)
        self.assertEqual(checked, {key for scope, key in data if scope == 'primary'})
        self.assertEqual(len(checked), 128)
        for method in 'UFD':
            fields = ('write_mse', 'read_mse', 'matched_product', 'crossed_product', 'negative')
            stats = [f'{mean(method, k):.8f}'.replace('-', '−') for k in fields]
            self.assertIn('|'+method+'|'+'|'.join(stats)+'|', note)
        for method in ('J', 'CU', 'CF', 'CD', 'XF', 'XD', 'KF', 'KD'):
            scope = 'a=0.93 r=-0.6 sigma=0.50 '+method
            stats = [f'{mean(scope, k):.9f}' for k in ('loss', 'gate', 'response')]
            self.assertIn('|'+method+'|'+'|'.join(stats)+'|', note)
        for field in ('C', 'X', 'K', 'I', 'X_minus_K'):
            lo, hi = [], []
            for a, r, s in CASES:
                key = f'a={a} r={r} sigma={s} '+field
                lo.append(1.e6*float(data['primary', key]['se']))
                hi.append(1.e6*float(data['primary', key+'_adjusted']['se']))
            stats = [f'{v:.5f}' for v in (min(lo), max(lo), min(hi), max(hi))]
            count = str(sum(x < y for x, y in zip(hi, lo, strict=True)))
            self.assertIn('|'+field.replace('_minus_', ' − ')+'|'+'|'.join([*stats, count])+'|', note)

        def direction(tag, field):
            record = data['primary', tag+' '+field]
            return (1 if float(record['joint_lower']) > 1.e-9 else
                    -1 if float(record['joint_upper']) < -1.e-9 else 0)

        for a, r, s in CASES:
            tag = f'a={a} r={r} sigma={s}'
            reverse = (r, s) == ('-0.6', '0.50')
            high = (r, s) == ('+0.6', '1.00')
            self.assertEqual(mean(tag, 'boundary'), 0.)
            self.assertEqual(mean(tag, 'negative_C_prediction'), float(reverse))
            for field, sign in [('C', -1 if reverse else 1), ('X', 1), ('K', 1),
                                ('I', -1), ('X_minus_K', 0)]:
                self.assertEqual(direction(tag, field), sign)
                self.assertEqual(direction(tag, field+'_adjusted'), sign)
                self.assertLess(float(data['primary', tag+' '+field+'_adjusted']['se']),
                                float(data['primary', tag+' '+field]['se']))
            for field in ('CF_minus_CU', 'CD_minus_CU'):
                self.assertEqual(direction(tag, field), 1)
            self.assertEqual(direction(tag, 'C_remainder'), 0)
            self.assertEqual(direction(tag, 'X_remainder'), int(high))
            self.assertEqual(direction(tag, 'K_remainder'), int(high and a == '0.99'))
            self.assertEqual(direction(tag, 'I_remainder'), -int(s == '1.00'))
        for method in 'UFD':
            self.assertEqual(mean(method, 'negative'), 0.)

    def test_transfer_width(self):
        import numpy as np
        from tools.plot_transfer_width import METRICS, GROUPS, values
        note = (ROOT/'docs'/'experiments'/'241.md').read_text()
        with (ROOT/'transfer_width.csv').open() as f:
            data = {r['metric']: r for r in csv.DictReader(f)}
        with (ROOT/'width_selection.csv').open() as f:
            prior, = [r for r in csv.DictReader(f) if r['metric'] == 'one_gap']
        with (ROOT/'transfer_width_pairs.csv').open() as f:
            pairs = list(csv.DictReader(f))
        count = len(pairs)
        with (ROOT/'transfer_width_inputs.csv').open() as f:
            total = sum(1 for _ in csv.DictReader(f))
        self.assertEqual(total, sum(int(p[k]) for p in pairs for k in ('strong_rows', 'weak_rows')))
        self.assertIn(f'{total:,}行', note)
        rows = [s.strip('|').split('|') for s in note.splitlines() if s.startswith('|')
                and not s.startswith('|---')]
        body = [r for r in rows if r[-1].startswith('[') or r[-1] in ('正', '負', '未確定')]
        records = [prior]+[r for r in data.values() if r['scope'] != 'description']
        self.assertEqual(len(body), 10)
        for i, (row, r) in enumerate(zip(body, records, strict=True)):
            x, lo, hi = [float(r[k])*1.e9 for k in ('mean', 'lower', 'upper')]
            printed = [f'{x:+.3f}'.replace('-', '−'),
                       f'[{lo:+.3f}, {hi:+.3f}]'.replace('-', '−')]
            if i < 2:
                self.assertEqual(row[2:], [f"{int(r['common']):,} / 65,536", *printed])
            else:
                self.assertEqual(row[1:], [*printed, '正' if lo > 0 else '負' if hi < 0 else '未確定'])
        intervals, coefficients = values()
        for i, r in enumerate([prior]+[data[k] for k in METRICS]):
            expect = [1.e9*float(r[k]) for k in ('mean', 'lower', 'upper')]
            np.testing.assert_array_equal(intervals[i], expect)
        for i, (prefix, label) in enumerate(zip(GROUPS, ('全体', '見送り', '初期幅ゼロ'), strict=True)):
            row, = [r for r in rows if r[0] == label and r[-1].replace(',', '').isdigit()]
            fields = [prefix+'_'+k for k in ('pairs', 'different', 'affected')]
            self.assertEqual(row[1:], [f'{sum(int(float(p[k])) for p in pairs):,}' for k in fields])
            terms = [1.e9*float(data[prefix+'_'+k]['mean']) for k in ('slope', 'curvature')]
            np.testing.assert_array_equal(coefficients[i], terms)
        self.assertEqual(int(data['one_gap']['common']), count)

    def test_augmented_read(self):
        from itertools import product
        import numpy as np
        from tools.plot_augmented_read import CASES, FIELDS, values
        _, data = read_tables(246, 'augmented_read.csv')
        note = (ROOT/'docs'/'experiments'/'246.md').read_text()
        rows = [s.strip('|').split('|') for s in note.splitlines() if s.startswith(('|0.', '|1.0|'))]
        self.assertEqual(len(rows), 116)
        chart = values()
        dims, rates, noise = ('17', '24', '64', '256'), ('0.5', '0.9', '1.0'), ('0.03', '0.30')
        for i, (p, b, s) in enumerate(product(dims, rates, noise)):
            base = f'p={p} beta={b} sigma={s} lag=all'
            for k, name in enumerate(('risk', 'loss')):
                actual = [float(data[base, name+'_'+m]['mean']) for m in 'KREO']
                self.assertEqual(rows[24*k+i], [s, p, b]+[f'{x:.7f}' for x in actual])
                if b == '1.0':
                    np.testing.assert_allclose(actual[:3], actual[0], atol=1.e-9, rtol=0.)
                if b != '1.0' and p == '17':
                    self.assertAlmostEqual(actual[1], actual[3], places=7)
        checked = set()
        for k, kind in enumerate(('risk', 'loss')):
            start = 48+k*28
            for i, (p, b, s) in enumerate(product(dims, rates[:2], noise)):
                base = f'p={p} beta={b} sigma={s} {kind}_'
                groups = [(rows[start+i], FIELDS)]
                if p != '17':
                    groups.append((rows[start+12+i], ('K_minus_O', 'R_minus_O', 'half')))
                for row, fields in groups:
                    self.assertEqual(row[:3], [b, p, s])
                    for printed, name in zip(row[3:], fields, strict=True):
                        rec = data['primary', base+name]
                        checked.add(base+name)
                        triple = [1000.*float(rec[h]) for h in ('mean', 'joint_lower', 'joint_upper')]
                        x, lo, hi = triple
                        self.assertEqual(printed, f'{x:+.6f} [{lo:+.6f}, {hi:+.6f}]'.replace('-', '−'))
                        if k and p != '17' and name in FIELDS:
                            self.assertEqual(CASES[i-4], (p, b, s))
                            np.testing.assert_array_equal(chart[FIELDS.index(name), i-4], triple)
        self.assertEqual(checked, {m for s, m in data if s == 'primary'})
        self.assertEqual(len(checked), 168)
        for i, (p, b) in enumerate(product(dims, rates)):
            base = f'p={p} beta={b} lag=all'
            keys = ('outside_R', 'outside_E', 'missing_K', 'missing_R', 'missing_E')
            expected = [f"{float(data[base, name]['mean']):.8f}" for name in keys]
            self.assertEqual(rows[104+i], [b, p, *expected])

        for p, b, s, phase in product(dims, rates[:2], noise, ('risk', 'loss')):
            tag = f'p={p} beta={b} sigma={s} {phase}_'

            def sign(field):
                record = data['primary', tag+field]
                return (1 if float(record['joint_lower']) > 0. else
                        -1 if float(record['joint_upper']) < 0. else 0)

            self.assertEqual(sign('K_minus_R'), 1)
            self.assertEqual(sign('E_minus_R'), 1)
            self.assertEqual(sign('K_minus_E'), 0 if (p, b) == ('17', '0.9') else 1)
            if p != '17':
                self.assertEqual(sign('K_minus_O'), 1)
                self.assertEqual(sign('R_minus_O'), 1)
                self.assertEqual(sign('half'), -1)
        ref = 'p=256 beta=0.5 sigma=0.03 lag=all'
        k, r, e, o = (float(data[ref, 'loss_'+method]['mean']) for method in 'KREO')
        self.assertIn(f'R の改善幅の約{(k-e)/(k-r):.0%}', note)
        self.assertIn(f'R が埋めた差は約{(k-r)/(k-o):.0%}', note)

    def test_sign_recall(self):
        from itertools import product
        import numpy as np
        from tools.plot_sign_recall import CASES, FIELDS, values
        _, archive = read_tables(247, 'sign_recall.csv')
        note = (ROOT/'docs'/'experiments'/'247.md').read_text()
        tables = []
        for line in note.splitlines():
            if line.startswith('|p|系列|'):
                tables.append([])
            if re.match(r'^\|(17|24|64|256)\|', line):
                tables[-1].append(line.strip('|').split('|'))
        modes = ('low', 'high', 'fall')
        cases = tuple(product(('17', '24', '64', '256'), modes))
        labels = dict(zip(modes, ('低', '高', '低下')))
        chart = values()
        for i, (p, mode) in enumerate(cases):
            base = f'p={p} {mode}'
            prefix = [p, labels[mode]]
            for j, keys in ((0, 'KREHMB'), (1, ('local_E', 'local_H', 'local_M', 'local_B')),
                            (7, ('none', 'unique', 'both', 'sign_error'))):
                scope = base+' lag=late' if not j else base
                precision = {0: 8, 1: 10, 7: 5}[j]
                scale = 100 if j == 7 else 1
                expected = [f"{scale*float(archive[scope, k]['mean']):.{precision}f}" for k in keys]
                self.assertEqual(tables[j][i], prefix+expected)
            if p != '17':
                self.assertEqual(CASES[i-3], (p, mode))
                for index, name in enumerate(FIELDS):
                    rec = archive['primary', base+' '+name]
                    np.testing.assert_array_equal(chart[index, i-3], [1000.*float(rec[k]) for k in
                                                                     ('mean', 'joint_lower', 'joint_upper')])
        checked = set()
        descriptions = (('loss KE', 'loss KR', 'loss KB'), ('loss EB', 'local EB', 'loss BR'),
                        ('loss HB', 'local HB'), ('loss HM', 'local HM'), ('loss MB', 'local MB'))
        for panel, fields in zip(tables[2:7], descriptions, strict=True):
            for row in panel:
                p, mode = row[:2]
                base = f"p={p} {modes[tuple(labels.values()).index(mode)]}"
                for item, key in zip(row[2:], fields, strict=True):
                    kind, pair = key.split()
                    label = base+' '+kind+'_'+'_minus_'.join(pair)
                    if ('primary', label) not in archive:
                        self.assertEqual(item, '—')
                        continue
                    checked.add(label)
                    rec = archive['primary', label]
                    x, lo, hi = [1000.*float(rec[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
                    self.assertEqual(item, f'{x:+.9f} [{lo:+.9f}, {hi:+.9f}]'.replace('-', '−'))
        self.assertEqual(checked, {k for kind, k in archive if kind == 'primary'})
        self.assertEqual(len(checked), 103)
        with (ROOT/'sign_recall_pairs.csv').open() as stream:
            reader = csv.reader(stream)
            names = next(reader)[1:]
            samples = np.array([list(map(float, row[1:])) for row in reader])
        rare = []
        for name, col in zip(names, samples.T, strict=True):
            count = np.count_nonzero(abs(col) > 1.e-9)
            if 10*count <= len(col):
                width, regime, key = name.split()
                kind, m, _, n = key.split('_')
                rare.append([width[2:], labels[regime], '出力' if kind == 'loss' else '1段',
                             m+' − '+n, str(np.count_nonzero(col)), str(count)])
        self.assertEqual(tables[8] if len(tables) == 9 else [], rare)

        def direction(width, regime, kind, methods):
            key = f"p={width} {regime} {kind}_{methods[0]}_minus_{methods[1]}"
            rec = archive['primary', key]
            if float(rec['joint_lower']) > 1.e-9:
                return 1
            if float(rec['joint_upper']) < -1.e-9:
                return -1
            return 0

        for p, mode in cases:
            self.assertEqual(direction(p, mode, 'loss', 'KB'), 1)
            for kind in ('loss', 'local'):
                if mode == 'fall':
                    expected = ({'17': 1, '24': 1, '64': 0, '256': -1} if kind == 'loss'
                                else {'17': 0, '24': -1, '64': -1, '256': -1})
                    self.assertEqual(direction(p, mode, kind, 'EB'), expected[p])
                    self.assertEqual(direction(p, mode, kind, 'HM'), 1)
                    if p != '17':
                        key = f'p={p} fall {kind}_M_minus_B'
                        self.assertFalse(np.any(samples[:, names.index(key)]))
                else:
                    self.assertEqual(direction(p, mode, kind, 'EB'), 1)
                if p != '17' and mode == 'low':
                    wins = p == '24' or (p == '64' and kind == 'local')
                    self.assertEqual(direction(p, mode, kind, 'MB'), int(wins))
        self.assertEqual(float(archive['p=17 fall', 'none']['mean']), 1)
        self.assertIn('12条件中10条件', note)
        self.assertIn('12条件中8条件', note)
