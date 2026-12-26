"""Choose output-correction strength from recent key overlaps on changing paths."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from correction_curve import (AGES, COUNT, PATTERNS, RHOS, SEEDS, active_losses, calibrate,
                              check_levels, collect, curve, intervals, read_scales, read_tables)
from route_window import KEEP, MID

TEST = range(54800, 55312)


def routes(keys, flags):
    """Use observed adjacent dot products only, with no shift labels or loss targets."""
    tail = keys[:, -2*KEEP-1:]
    dot = (tail[:, 1:]*tail[:, :-1]).sum(-1)
    return np.stack([dot[:, -KEEP:].mean(-1) > MID, dot.mean(-1) > MID, flags[2]])


FIELDS = ('active', 'strong', 'different_192', 'different_root', 'vs_full', 'vs_strong',
          'vs_weak', 'vs_mid', 'vs_reverse', 'vs_coin', 'vs_192', 'vs_root', 'vs_none')


def compare(flags, half, full):
    recent, longer, root = flags
    linear, q = curve(half, full)[:, 1:3].T
    def at(t):
        return t*(linear+t*q)
    strong, weak = at(1.5), at(.75)
    selected = np.where(recent, strong, weak)
    reverse = np.where(recent, weak, strong)
    return np.stack([np.ones_like(full), recent, recent != longer, recent != root,
                     selected-full, selected-strong, selected-weak, selected-at(1.125),
                     selected-reverse, selected-(strong+weak)/2,
                     selected-np.where(longer, strong, weak),
                     selected-np.where(root, strong, weak), selected], axis=-1)


def aggregate(n, active):
    result = np.zeros((n, 2, len(PATTERNS), len(AGES), len(FIELDS)))
    if active is not None:
        dest, flags, half, full = active
        np.add.at(result, tuple(dest.T), compare(flags, half, full))
    return result/COUNT


def report(out, y):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['before', 'after', 'pattern', 'age', *FIELDS, *[f+'_se' for f in FIELDS],
                     *[f+s for f in FIELDS[4:] for s in ('_lower', '_upper')]])
    both = np.concatenate([y, y.mean(1, keepdims=True)], axis=1)
    grouped = np.concatenate([both, both.mean(3, keepdims=True)], axis=3)
    data = grouped.reshape(len(y), -1, len(FIELDS))
    bounds = intervals(data[..., 4:].reshape(len(y), -1))[:, :2].reshape(data.shape[1], -1)
    stats = np.column_stack([data.mean(0), data.std(0, ddof=1)/np.sqrt(len(y)), bounds])
    labels = [(a, b, p, age) for a, b in (RHOS, RHOS[::-1], ('both', 'both'))
              for p in PATTERNS for age in (*AGES, 'all')]
    for label, row in zip(labels, stats, strict=True):
        writer.writerow([*label, *[f'{v:.12g}' for v in row]])


def run(out, scales, levels, training, seeds=TEST):
    check_levels(levels)
    batches = [seeds[i:i+6] for i in range(0, len(seeds), 6)]
    with Pool(4) as pool:
        records = pool.starmap(active_losses, [(s, scales, levels, training, routes) for s in batches])
    report(out, np.concatenate([aggregate(len(s), r) for s, r in zip(batches, records, strict=True)]))


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    run(sys.stdout, scales, levels, training)
