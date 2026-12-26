"""Clip training increments within each correction direction, score raw output loss."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

import direction_threshold as prior
from route_threshold import (AGES, COUNT, PATTERNS, RHOS, SEEDS, TRAIN, calibrate,
                             check_levels, coefficient, collect, contrasts, dataset, events,
                             optimum, read_levels, read_scales, read_tables, simulate, write_report)

TEST = range(86600, 87624)
METRICS = ('vs_base', 'vs_raw', 'vs_common', 'raw_vs_base', 'up_vs_raw', 'down_vs_raw',
           'up_changed', 'down_changed', 'up_switched', 'down_switched')


def fit(cuts, delta, clip):
    if clip and len(delta):
        limit = np.quantile(abs(delta), .9)
        return optimum(cuts, np.clip(delta, -limit, limit)), limit
    return optimum(cuts, delta), None


def sensitivity(seed, cuts, delta, ids, clip):
    t, limit = fit(cuts, delta, clip)
    chosen = cuts <= t

    def refit(keep):
        return fit(cuts[keep], delta[keep], clip)[0]

    def changed(other):
        return np.count_nonzero(chosen != (cuts <= other))

    loo = [refit(seed != j) for j in ids]
    peaks = np.zeros(ids.max()+1)
    np.maximum.at(peaks, seed, abs(delta))
    largest = ids[np.argsort(-peaks[ids], kind='stable')[:10]]
    trimmed = refit(~np.isin(seed, largest))
    return (t, limit, chosen.sum(), min(loo), max(loo), max(map(changed, loo)),
            trimmed, changed(trimmed))


def train(out, records):
    n, seed, cuts, delta, _, up = events(records, with_direction=True)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample', 'direction', 'method', 'split', 'threshold', 'limit',
                     'switched', 'loo_min', 'loo_max', 'loo_max_changed',
                     'drop10_threshold', 'drop10_changed'])
    ids = np.arange(n)
    thresholds = [optimum(cuts, delta)]
    for label, block in [('all', ids), *[(f'quarter_{i+1}', b)
                                         for i, b in enumerate(np.array_split(ids, 4))]]:
        active = np.isin(seed, block)
        for clip in (False, True):
            for name, direction in zip(prior.DIRECTIONS, (up, ~up)):
                mask = active & direction
                stats = sensitivity(seed[mask], cuts[mask], delta[mask], block, clip)
                writer.writerow([label, name, 'clip' if clip else 'raw', mask.sum(), *stats])
                if label == 'all':
                    thresholds.append(stats[0])
    return tuple(thresholds)


def aggregate(n, record, thresholds):
    common, u, d, cu, cd = thresholds
    raw = prior.aggregate(n, record, (common, u, d))
    clipped = prior.aggregate(n, record, (common, cu, cd))

    def metric(x, key):
        return x[..., prior.METRICS.index(key)]

    def diff(key):
        return metric(clipped, key)-metric(raw, key)

    # Within a direction the two sets of switches are nested by construction.
    return np.stack([metric(clipped, 'vs_base'), diff('vs_base'), metric(clipped, 'vs_common'),
                     metric(raw, 'vs_base'), diff('up_vs_base'), diff('down_vs_base'),
                     abs(diff('up_switched')), abs(diff('down_switched')),
                     metric(clipped, 'up_switched'), metric(clipped, 'down_switched')], axis=-1)


def report(out, records, thresholds):
    data = np.concatenate([aggregate(n, r, thresholds) for n, r in records])
    write_report(out, contrasts(data), METRICS)


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    with open(sys.argv[2]) as stream:
        codebook = read_levels(stream)
    with open(sys.argv[3]) as stream:
        beta = coefficient(stream)
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        def records(seeds):
            return dataset(pool, scales, levels, training, (codebook, beta), seeds, simulate)
        with open(sys.argv[4], 'w') as out:
            thresholds = train(out, records(TRAIN))
        report(sys.stdout, records(TEST), thresholds)
