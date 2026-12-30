"""Recalculate simultaneous intervals from published paired observations."""
import argparse
import csv
from pathlib import Path

import numpy as np


def resampled_means(x, indices):
    """Count each sampled row once, avoiding a draws × seeds × metrics tensor."""
    counts = np.stack([np.bincount(row, minlength=len(x)) for row in indices])
    return (counts @ x)/len(x)


def read_pairs(summary_path, expected_seeds=None):
    """Read matching primary columns, retaining the older lag layout of experiment 197."""
    with summary_path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if (not fields or fields[0] not in ('scope', 'lag') or fields[1:] !=
                ['metric', 'seeds', 'mean', 'se', 'joint_lower', 'joint_upper', 'multiplier']):
            raise ValueError('unexpected summary header')
        rows = list(reader)
    group = fields[0]
    if (any(None in row or None in row.values() for row in rows) or
            len({(r[group], r['metric']) for r in rows}) != len(rows)):
        raise ValueError('incomplete or duplicate summary row')
    if group == 'lag':
        primary = [r for r in rows if r['lag'] == 'all' and
                   r['metric'] in ('state_minus_path', 'state_minus_swap')]
        columns = [r['metric'] for r in rows if r['lag'] == 'all']
        if [r['metric'] for r in primary] != ['state_minus_path', 'state_minus_swap']:
            raise ValueError('missing marked-gate contrasts')
    else:
        primary = [r for r in rows if r['scope'] == 'primary']
        columns = [r['metric'] for r in primary]
    primary_keys = {(r[group], r['metric']) for r in primary}
    for r in rows:
        stats = [r[k] != '' for k in ('joint_lower', 'joint_upper', 'multiplier')]
        if stats != [(r[group], r['metric']) in primary_keys]*3:
            raise ValueError('incomplete or misplaced joint interval')
    pairs_path = summary_path.with_name(summary_path.stem+'_pairs.csv')
    with pairs_path.open(newline='') as stream:
        reader = csv.reader(stream)
        if not primary or next(reader, []) != ['seed', *columns]:
            raise ValueError('primary metric names must match the paired file')
        seeds, values = [], []
        for row in reader:
            if len(row) != 1+len(columns):
                raise ValueError('wrong number of columns in paired file')
            seeds.append(int(row[0]))
            values.append([float(x) for x in row[1:]])
    if (len(seeds) < 2 or len(set(seeds)) != len(seeds) or
            any(int(r['seeds']) != len(seeds) for r in rows)):
        raise ValueError('seed counts do not match')
    if expected_seeds is not None and list(expected_seeds) != seeds:
        raise ValueError('seed sequence does not match the declared evaluation set')
    x = np.asarray(values)
    if not np.isfinite(x).all():
        raise ValueError('non-finite seed data')
    if group == 'lag':
        for other in ('path', 'swap'):
            diff = x[:, columns.index('state')]-x[:, columns.index(other)]
            np.testing.assert_array_equal(diff, x[:, columns.index('state_minus_'+other)])
        x = x[:, [columns.index(row['metric']) for row in primary]]
    return primary, x


def verify(summary_path, rng_seed, *, expected_seeds=None):
    primary, x = read_pairs(summary_path, expected_seeds)
    n = len(x)
    mean = np.array([column.mean() if np.ptp(column) else column[0] for column in x.T])
    se = np.sqrt(np.sum((x-mean)**2, axis=0)/((n-1)*n))
    rng = np.random.default_rng(rng_seed)
    maxima = []
    residuals = x-mean
    for _ in range(250):
        chosen = rng.choice(n, (80, n))
        diff = resampled_means(residuals, chosen)
        maxima.extend(np.max(np.abs(np.divide(diff, se, out=np.zeros_like(diff), where=se > 0)), 1))
    multiplier = np.percentile(maxima, 95)
    result = np.column_stack([mean, se, mean-multiplier*se, mean+multiplier*se,
                              np.full(len(primary), multiplier)])
    expected = [[float(r[k]) for k in ('mean', 'se', 'joint_lower', 'joint_upper', 'multiplier')]
                for r in primary]
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-14, equal_nan=False)
    print(f'{summary_path.name} — checked {n} rows and {len(primary)} joint intervals.', flush=True)
    return len(primary)


def marked_reports(numbers=None):
    """Resolve the marked-value studies from numbered notes, not from a manual file list."""
    if __package__:
        from .catalog import ROOT, pages
        from .reproduce import recipe
        from .seed_audit import ranges
    else:
        from catalog import ROOT, pages
        from reproduce import recipe
        from seed_audit import ranges

    available = [int(p.stem) for p in pages() if int(p.stem) >= 197 and int(p.stem) not in (208, 241)]
    if numbers is None:
        numbers = available
    if not numbers or len(set(numbers)) != len(numbers):
        raise ValueError('異なる実験番号を1つ以上指定してください')
    reports = []
    for number in numbers:
        if number not in available:
            raise ValueError(f'実験{number}は集計済みの指定値実験の対象外です')
        commands, outputs = recipe(number)
        paired, = [path for path in outputs if path.endswith('_pairs.csv')]
        cmd, = [c for c in commands if paired in c.args]
        if not cmd.target or cmd.target.removesuffix('.csv')+'_pairs.csv' != paired:
            raise ValueError(f'実験{number}の集計と比較表の対応を確認してください')
        seeds = ranges(ROOT/commands[0].script)['TEST']
        # The 32 sequences in each block of experiment 219 share a denominator.
        if number == 219:
            if len(seeds) % 32:
                raise ValueError('実験219でブロックの最後が欠けています')
            seeds = seeds[::32]
        reports.append((number, ROOT/cmd.target, seeds))
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path, nargs='?')
    parser.add_argument('rng_seed', type=int, nargs='?')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--marked', action='store_true', help='結果のある指定値実験をすべて検算')
    mode.add_argument('--experiment', nargs='+', type=int, help='検算する指定値実験の番号')
    args = parser.parse_args(argv)
    if not (args.marked or args.experiment):
        if args.summary is None or args.rng_seed is None:
            parser.error('集計CSVと抽出用シード、または --experiment / --marked を指定してください')
        verify(args.summary, args.rng_seed)
        return
    if args.summary is not None or args.rng_seed is not None:
        parser.error('番号指定による検算にはCSVと抽出用シードを指定できません')
    try:
        reports = marked_reports(args.experiment)
    except ValueError as exc:
        parser.error(str(exc))
    total = sum(verify(path, number, expected_seeds=seeds) for number, path, seeds in reports)
    print(f'{len(reports)}件の実験、{total:,}個の95%同時区間を照合しました。')


if __name__ == '__main__':
    main()
