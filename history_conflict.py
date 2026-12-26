"""Compare correction strengths when recent and longer key histories disagree."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from recent_strength import FIELDS as BASE_FIELDS
from recent_strength import (COUNT, MID, PATTERNS, RHOS, SEEDS, active_losses, calibrate,
                             check_levels, collect, compare, intervals, read_scales,
                             read_tables, routes)

TEST = range(55500, 56012)
AGES = np.array([72, 78, 84, 90])
PULSE = 60


def histories(keys, flags):
    tail = keys[:, -13:]
    current = (tail[:, :-1]*tail[:, 1:]).sum(-1).mean(-1) > MID
    return np.vstack([routes(keys, flags), current])


FIELDS = ('active', 'strong', 'different_192', 'different_root', 'different_12',
          'vs_192', 'vs_12', 'vs_root', 'vs_full', 'long_vs_full', 'current_vs_full',
          'vs_strong', 'vs_weak', 'vs_none', 'benefit', 'harm')


def contrast(flags, half, full):
    recent, current = flags[0], flags[3]
    y = dict(zip(BASE_FIELDS, compare(flags[:3], half, full).T, strict=True))
    # The reversed policy changes strength on exactly the rows where two flags differ.
    y['different_12'] = recent != current
    y['vs_12'] = np.where(y['different_12'], y['vs_reverse'], 0.)
    y['long_vs_full'] = y['vs_full']-y['vs_192']
    y['current_vs_full'] = y['vs_full']-y['vs_12']
    y['benefit'] = np.maximum(-y['vs_192'], 0.)
    y['harm'] = np.maximum(y['vs_192'], 0.)
    return np.column_stack([y[k] for k in FIELDS])


def aggregate(n, active):
    result = np.zeros((n, 2, len(PATTERNS), len(AGES), len(FIELDS)))
    if active is not None:
        dest, flags, half, full = active
        np.add.at(result, tuple(dest.T), contrast(flags, half, full))
    return result/COUNT


def report(out, y):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['before', 'after', 'pattern', 'age', *FIELDS, *[f+'_se' for f in FIELDS],
                     *[f+s for f in FIELDS[5:] for s in ('_lower', '_upper')]])
    both = np.concatenate([y, y.mean(1, keepdims=True)], axis=1)
    patterns = np.concatenate([both, both[:, :, :1]-both[:, :, 1:2]], axis=2)
    grouped = np.concatenate([patterns, patterns.mean(3, keepdims=True)], axis=3)
    data = grouped.reshape(len(y), -1, len(FIELDS))
    bounds = intervals(data[..., 5:].reshape(len(y), -1))[:, :2].reshape(data.shape[1], -1)
    stats = np.column_stack([data.mean(0), data.std(0, ddof=1)/np.sqrt(len(y)), bounds])
    labels = [(a, b, p, age) for a, b in (RHOS, RHOS[::-1], ('both', 'both'))
              for p in (*PATTERNS, 'step_minus_pulse') for age in (*AGES, 'all')]
    for label, row in zip(labels, stats, strict=True):
        writer.writerow([*label, *[f'{v:.12g}' for v in row]])


def run(out, scales, levels, training, seeds=TEST):
    check_levels(levels)
    batches = [seeds[i:i+6] for i in range(0, len(seeds), 6)]
    with Pool(4) as pool:
        records = pool.starmap(active_losses, [(s, scales, levels, training, histories, AGES, PULSE)
                                               for s in batches])
    report(out, np.concatenate([aggregate(len(s), r) for s, r in zip(batches, records, strict=True)]))


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    run(sys.stdout, scales, levels, training)
