"""Check the identities preserved in the aggregate tables for experiments 129–160."""
import csv
from math import fsum, isfinite

if __package__:
    from .reproduce import ROOT, recipe
else:
    from reproduce import ROOT, recipe

QUARTERS = tuple(f'quarter_{i}' for i in range(1, 5))
PATTERNS = ('step', 'pulse', 'pulse_minus_step')
# A missing triplet or a dropped simultaneous interval should be detected too.
SIZES = (20, 12, 15, 12, 23, 27, 18, 22, 17, 17, 17, 18, 28, 15, 13, 94, 26, 20, 24, 10)
JOINT = {129: 10, 137: 6, 141: 6, 142: 2, 143: 1}
GROUP_SIZES = (3, 9, 9, 12, 3, 7, 9, 9, 7, 7, 3, 9)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(actual, *terms):
    """Use the scale before addition, including for nearly cancelling group means."""
    expected = fsum(terms)
    limit = 2e-11 * max(map(abs, (actual, *terms)))
    require(abs(actual - expected) <= limit, f'{actual} != {expected} (terms {terms})')


def check_patterns(number, table):
    metrics = {m for _, m in table}
    require(len(metrics) == SIZES[number - 129], 'metric count')
    critical = None
    joint = 0
    for metric in sorted(metrics):
        step, pulse, diff = (table[pattern, metric] for pattern in PATTERNS)
        for field in ('mean', *QUARTERS):
            equal(diff[field], pulse[field], -step[field])
        for r in (step, pulse, diff):
            equal(r['mean'], *(r[q] / 4 for q in QUARTERS))
            require(r['se'] >= 0, 'negative standard error')
            if 'joint_lower' not in r and 'joint_upper' not in r:
                continue
            joint += 1
            require(r is not diff and r['se'] > 0, 'invalid joint comparison')
            left = (r['mean'] - r['joint_lower']) / r['se']
            right = (r['joint_upper'] - r['mean']) / r['se']
            if critical is None:
                critical = left
            require(left > 0 and right > 0, 'reversed interval')
            equal(left, critical)
            equal(right, critical)
    require(joint == JOINT.get(number, 4), 'simultaneous interval count')
    return joint


def check_groups(number, table):
    """Group denominators can differ across quarters. Never average their ratios."""
    require(len(table) == GROUP_SIZES[number - 149], 'group count')
    for field in (('mean', *QUARTERS) if number < 159 else ('mean',)):
        v = {m: row[field] for m, row in table.items()}

        def gap(prefix='', suffix='gap'):
            equal(v[prefix + suffix], v[prefix + 'strong'], -v[prefix + 'weak'])

        if number in (149, 153, 159):
            gap(suffix='paired_gap' if number == 159 else 'strong_minus_weak')
            if number == 153 and field == 'mean':
                for x in ('strong', 'weak'):
                    equal(v[x], table[x]['quadratic_sum'] / table[x]['mass'])
        elif number in (150, 151, 152, 155):
            keys = {150: ('linear', 'quadratic', 'total'), 152: ('free', 'clipped', 'contrast', 'total'),
                    155: ('conditional', 'frequency', 'overall')}[150 if number == 151 else number]
            for key in keys:
                gap(key + '_', 'strong_minus_weak')
            for group in ('strong', 'weak'):
                if number == 155:
                    equal(v['overall_' + group], v['frequency_' + group] * v['conditional_' + group])
                else:
                    a, b = (v[k + '_' + group] for k in keys[:2])
                    equal(v['total_' + group], a, b)
                    if number == 152:
                        equal(v['contrast_' + group], a, -b)
        elif number == 154:
            gap('mass_')
            equal(v['quadratic_gap'], v['mass_contribution'], v['displacement_contribution'])
            mid = (v['mass_strong'] + v['mass_weak']) / 2
            equal(v['displacement_contribution'], mid * v['displacement_gap'])
        elif number == 156:
            for x, y in (('coefficient', 'weight'), ('weight', 'coefficient')):
                gap(x + '_')
                mid = (v[y + '_strong'] + v[y + '_weak']) / 2
                equal(v[x + '_contribution'], v[x + '_gap'] * mid)
            equal(v['conditional_gap'], v['weight_contribution'], v['coefficient_contribution'])
        elif number in (157, 158, 160):
            a, b = {157: ('equal', 'pooled'), 158: ('seed', 'row'), 160: ('eligible', 'common')}[number]
            gap(a + '_')
            gap(b + '_')
            equal(v[a + '_minus_' + b + '_gap'], v[a + '_gap'], -v[b + '_gap'])
            if number == 160:
                for x in ('strong', 'weak'):
                    equal(v[x + '_change'], v['eligible_' + x], -v['common_' + x])


def read(number):
    name, = [f for f in recipe(number)[1] if not f.endswith(('_threshold.csv', '_fit.csv'))]
    table = {}
    with (ROOT / name).open(newline='') as stream:
        for row in csv.DictReader(stream):
            key = row.pop('metric')
            if number < 149:
                key = row.pop('pattern'), key
            require(key not in table and None not in row and None not in row.values(), f'bad row {key}')
            r = {k: float(v) for k, v in row.items() if v != ''}
            require(all(map(isfinite, r.values())), f'nonfinite {key}')
            require(r['lower'] <= r['upper'], f'reversed interval {key}')
            table[key] = r
    return table


def verify():
    rows = intervals = 0
    for n in range(129, 161):
        try:
            table = read(n)
            rows += len(table)
            if n < 149:
                intervals += check_patterns(n, table)
            else:
                check_groups(n, table)
        except (KeyError, ValueError, ZeroDivisionError) as exc:
            raise ValueError(f'experiment {n} — {exc}') from exc
    return rows, intervals


if __name__ == '__main__':
    count, joint = verify()
    print(f'129–160 — checked {count} aggregate rows, including {joint} simultaneous intervals.')
