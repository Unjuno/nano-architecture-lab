"""Recompute intervals for experiments 161–196, 208 and 241 from the published common seeds."""
import argparse
import csv
from math import comb
from pathlib import Path

import numpy as np

if __package__:
    from .reproduce import ROOT, recipe
    from .seed_audit import ranges
    from .verify_seed_report import resampled_means
else:
    from reproduce import ROOT, recipe
    from seed_audit import ranges
    from verify_seed_report import resampled_means

EXPERIMENTS = (*range(161, 197), 208, 241)
# Some studies reused an earlier reporter with a fixed resampling seed.
RESAMPLE_SEEDS = {161: 149, 162: 149, 166: 165, 169: 168}
LAYOUT = {
    161: 'strong weak paired_gap',
    162: 'strong weak paired_gap',
    163: 'wins losses ties rate',
    164: 'row_ties strong_mean weak_mean mean_win row_rate mean_minus_row',
    165: 'strong_total weak_total total_gap linear_gap quadratic_gap',
    166: 'strong_absolute weak_absolute absolute_gap worsening_gap improvement_gap',
    167: 'strong_improved weak_improved strong_gain weak_gain',
}


def read(path):
    with Path(path).open(newline='') as f:
        source = csv.DictReader(f)
        names = source.fieldnames
        rows = list(source)
    if (not rows or len(names) != len(set(names)) or
            any(None in row or None in row.values() for row in rows)):
        raise ValueError(f'incomplete or duplicate fields in {path}')
    return names, rows


def close(value, expected):
    np.testing.assert_allclose(np.asarray(value, float), expected, rtol=1.e-10, atol=1.e-18,
                               equal_nan=False)


def samples(data, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([resampled_means(data, rng.choice(len(data), (100, len(data))))
                           for _ in range(200)])


def gains(values):
    """Transform averages first. The conditional size is not a mean of ratios."""
    gain, frequency = values[..., :2], values[..., 2:]
    size = np.divide(gain, frequency, out=np.full_like(gain, np.nan), where=frequency > 0.)
    return np.stack([gain, frequency, size], axis=-1)


def columns(number, keys, data, rows):
    """Check paired identities and return one column per published statistic."""
    table = dict(zip(keys, data.T, strict=True))
    a, b = data[:, :2].T
    if number in (161, 162):
        x, y, gap = data[:, 2:].T
        close(gap, x-y)
        if number == 161:
            for group, row in zip((a, b), rows[:2], strict=True):
                close(row['rows_in_common'], group.sum())
            return keys[2:], data[:, 2:]
        r, = rows
        pos, neg = (gap > 0.).sum().item(), (gap < 0.).sum().item()
        n = pos+neg
        if not n:
            raise ValueError('no untied comparisons')
        close([r[k] for k in ('positive', 'negative', 'ties', 'positive_fraction')],
              [pos, neg, len(gap)-n, pos/n])
        # Symmetry gives an independent evaluation of the inclusive upper tail.
        close(r['p_greater'], sum(comb(n, k) for k in range(neg+1))/(2**n))
        return ['paired_gap'], gap[:, None]
    if number == 163:
        r, = rows
        wins, losses, ties, rate = data[:, 2:].T
        close(wins+losses+ties, a*b)
        close(rate, (wins+.5*ties)/(a*b))
        close([r[k] for k in ('wins', 'losses', 'ties')], data[:, 2:5].sum(0))
        close(r['pooled_rate'], (wins.sum()+.5*ties.sum())/(a*b).sum())
        return ['rate'], rate[:, None]
    if number == 164:
        close(table['mean_win'], (table['strong_mean'] > table['weak_mean']).astype(float))
        close(table['mean_minus_row'], table['mean_win']-table['row_rate'])
        return keys[-3:], data[:, -3:]
    if number in (165, 166):
        close(data[:, 4], data[:, 2]-data[:, 3])
        close(data[:, 4], data[:, 5]+data[:, 6])
        close([rows[0][k] for k in ('strong', 'weak')], data[:, 2:4].mean(0))
        return [k.removesuffix('_gap') for k in keys[-3:]], data[:, -3:]
    if number == 167:
        if np.any((data[:, 2:4] < 0.) | (data[:, 2:4] > data[:, :2])):
            raise ValueError('invalid improved-row count')
        x = np.column_stack([data[:, -2:], data[:, 2:4]/data[:, :2]])
        return ['improvement', 'frequency', 'conditional_size'], x
    for name, value in table.items():
        left, sep, right = name.partition('_minus_')
        if sep and left in table and right in table:
            close(value, table[left]-table[right])
    if number == 208:
        close(table['either_gap'], table['both_gap']+table['one_gap'])
        close(table['midpoint_gap'], .5*table['either_gap']+table['curvature_credit'])
    elif number == 241:
        for field in ('gap', 'pairs', 'different', 'curvature', 'slope'):
            close(table['one_'+field], table['skipped_'+field]+table['zero_'+field])
        close(table['one_gap'], table['own']-table['exchange'])
        close(table['one_minus_pre'], table['one_gap']-table['pre_gap'])
        close(table['skipped_minus_zero'], table['skipped_gap']-table['zero_gap'])
        close(table['midpoint_gap'], .5*table['one_gap']+.25*table['one_curvature'])
        for group in ('one', 'skipped', 'zero'):
            close(table[group+'_gap'], -table[group+'_slope']-table[group+'_curvature'])
            pairs, moved, affected = (table[group+'_'+key] for key in ('pairs', 'different', 'affected'))
            if (np.any(moved < 0.) or np.any(moved > pairs) or np.any(2*pairs > a+b)
                    or np.any(moved != np.floor(moved)) or np.any(pairs != np.floor(pairs))
                    or np.any(affected != (moved > 0.)) or np.any(table[group+'_curvature'] < 0.)):
                raise ValueError('inconsistent pair counts or curvature')
    return keys[2:], data[:, 2:]


def compare(number, summary, pairs, seeds):
    """Return the number of intervals, keeping description-only columns out."""
    _, rows = read(summary)
    header, observations = read(pairs)
    count = len(observations)
    groups = ['selected_rows', 'other_rows'] if number in (168, 169) else ['strong_rows', 'weak_rows']
    if header[:3] != ['seed', *groups] or count < 2:
        raise ValueError(f'invalid seed or group columns for {number}')
    if number in LAYOUT and header[3:] != LAYOUT[number].split():
        raise ValueError('incorrect common-seed column names')
    ids = [int(r['seed']) for r in observations]
    if ids != sorted(set(ids)) or not all(i in seeds for i in ids):
        raise ValueError('unrecognized or repeated common seed')
    values = np.array([[float(r[k]) for k in header[1:]] for r in observations])
    if (not np.isfinite(values).all() or np.any(values[:, :2] < 1.) or
            np.any(values[:, :2] != np.floor(values[:, :2]))):
        raise ValueError('invalid paired observations')
    for r in rows:
        if 'seeds' in r and int(r['seeds']) != len(seeds):
            raise ValueError('test sample size differs')
        if number == 164:
            if int(r['used']) != count or int(r['mean_ties'])+count != int(r['common']):
                raise ValueError('incorrect tie count')
        elif int(r.get('common', r.get('common_seeds'))) != count:
            raise ValueError('paired sample size differs')
        if groups[0] in r:
            close([r[k] for k in groups], values[:, :2].sum(0))
    names, data = columns(number, header[1:], values, rows)
    if len(rows) != len(names) or any(r.get('metric', r.get('term', k)) != k
                                     for k, r in zip(names, rows, strict=True)):
        raise ValueError('statistic names or order differ')
    point = data.mean(0)
    draws = samples(data, RESAMPLE_SEEDS.get(number, number))
    if number == 167:
        center = gains(point)
        close([[r[k] for r in rows] for k in ('strong', 'weak')], center)
        point = center[0]-center[1]
        estimates = gains(draws)
        draws = estimates[:, 0]-estimates[:, 1]
        close([r['valid_draws'] for r in rows], np.isfinite(draws).sum(0))
    if number == 161:
        leave = (point*count-data)/(count-1)
        for name, expected in [('median', np.median(data, 0)), ('positive', (data > 0).sum(0)),
                               ('zero', (data == 0).sum(0)), ('leave_one_out_min', leave.min(0)),
                               ('leave_one_out_max', leave.max(0))]:
            close([r[name] for r in rows], expected)
    field = 'mean_gap' if number == 162 else 'gap' if 165 <= number <= 167 else 'mean'
    close([r[field] for r in rows], point)
    lo, hi = 'lower', 'upper'
    if number == 170:
        # The two unstandardized deviations share one maximum in this experiment.
        lo, hi = 'joint_lower', 'joint_upper'
        radius = np.percentile(abs(draws[:, :2]-point[:2]).max(1), 95.)
        expected = np.array([point[:2]-radius, point[:2]+radius])
    elif number in (208, 241):
        end = 5 if number == 208 else 9
        scopes = ['primary']+['secondary']*(end-1)+['description']*(len(rows)-end)
        if [r['scope'] for r in rows] != scopes:
            raise ValueError('incorrect primary or secondary labels')
        se = data.std(0, ddof=1)/np.sqrt(count)
        close([r['se'] for r in rows], se)
        deviations = abs(draws[:, 1:end]-point[1:end])
        common = np.divide(deviations, se[1:end], out=np.zeros_like(deviations), where=se[1:end] > 0.)
        critical = np.percentile(common.max(1), 95.)
        close([r['multiplier'] for r in rows[1:end]], [critical]*(end-1))
        if any(r['multiplier'] for r in [rows[0], *rows[end:]]):
            raise ValueError('unexpected joint multiplier')
        expected = np.column_stack([np.percentile(draws[:, 0], [2.5, 97.5]),
                                    point[1:end]+np.array([[-1.], [1.]])*se[1:end]*critical])
    else:
        expected = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    total = expected.shape[1]
    if any(r[lo] or r[hi] for r in rows[total:]):
        raise ValueError('unexpected interval on a descriptive row')
    close([[r[k] for r in rows[:total]] for k in (lo, hi)], expected)
    return total


def verify(number):
    if number not in EXPERIMENTS:
        raise ValueError('expected experiment 161–196, 208 or 241')
    commands, outputs = recipe(number)
    pairs, = [p for p in outputs if p.endswith('_pairs.csv')]
    run, = [c for c in commands if pairs in c.args]
    seeds = ranges(ROOT/run.script)['TEST']
    return compare(number, ROOT/run.target, ROOT/pairs, seeds)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('numbers', nargs='*', type=int)
    args = parser.parse_args(argv)
    numbers = args.numbers or EXPERIMENTS
    if len(numbers) != len(set(numbers)) or not set(numbers) <= set(EXPERIMENTS):
        parser.error('実験161〜196、208、241の異なる番号を指定してください')
    count = 0
    for number in numbers:
        n = verify(number)
        count += n
        print(f'実験{number}　{n}区間が一致', flush=True)
    print(f'{len(numbers)}件、計{count}区間をシード別の表から照合しました。')


if __name__ == '__main__':
    main()
