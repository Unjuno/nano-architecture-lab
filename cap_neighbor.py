"""Cap per-seed leverage in the paired neighbor fit and remeasure readout loss."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from fit_neighbor import (AGES, PATTERNS, RHOS, SEEDS, TRAIN, TEST as CHECK, FIELDS,
                          aggregate, batches, calibrate, check_levels, collect, intervals,
                          read_scales, read_tables, training_stats)

TEST = range(59000, 59512)
CAP = .02


def weights(square, cap):
    """Normalize proportional weights, redistributing excess to unsaturated seeds."""
    if not 0 < cap <= 1 or np.any(square < 0):
        raise ValueError('invalid leverage or cap')
    remaining = square > 0
    if remaining.sum()*cap < 1:
        raise ValueError('too few informative seeds for this cap')
    w = np.zeros_like(square, dtype=float)
    while remaining.any():
        w[remaining] = (1-w[~remaining].sum())*square[remaining]/square[remaining].sum()
        over = remaining & (w > cap)
        if not over.any():
            break
        w[over] = cap
        remaining[over] = False
    return w


def estimate(stats, cap):
    cross, square = stats[:, :2].T
    slopes = np.divide(cross, square, out=np.zeros_like(cross, dtype=float), where=square > 0)
    return weights(square, cap) @ slopes


def diagnostic(stats, cap):
    w = weights(stats[:, 1], cap)
    beta = estimate(stats, cap)
    loo = np.array([estimate(np.delete(stats, i, axis=0), cap) for i in range(len(stats))])
    return (beta, w.max(), np.isclose(w, cap).sum(), 1/(w@w), loo.min(), loo.max(),
            abs(loo-beta).max(), (loo*beta < 0).sum())


def summarize(out, train, check):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample', 'cap', 'beta', 'max_weight', 'saturated', 'effective_seeds',
                     'loo_min', 'loo_max', 'max_abs_change', 'sign_flips'])
    for name, stats in [('train', train), ('check', check)]:
        for cap in (1., CAP):
            writer.writerow([name, cap, *diagnostic(stats, cap)])


def report(out, records, train):
    beta, original = (estimate(train, cap) for cap in (CAP, 1.))
    def evaluate(b):
        return np.concatenate([aggregate(n, r, b) for n, r in records])
    y, ref = evaluate(beta), evaluate(original)
    # Subtract two contrasts sharing the same baseline, before resampling.
    extra = np.stack([y[..., FIELDS.index(k)]-ref[..., FIELDS.index(k)]
                      for k in ('vs_none', 'mse_vs_power')], axis=-1)
    y = np.concatenate([y, extra], axis=-1)
    names = (*FIELDS, 'vs_uncapped', 'mse_vs_uncapped')
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['before', 'after', 'pattern', 'age', *names, *[k+'_se' for k in names],
                     *[k+s for k in names[4:] for s in ('_lower', '_upper')]])
    both = np.concatenate([y, y.mean(1, keepdims=True)], axis=1)
    grouped = np.concatenate([both, both.mean(3, keepdims=True)], axis=3)
    data = grouped.reshape(len(y), -1, len(names))
    bounds = intervals(data[..., 4:].reshape(len(y), -1))[:, :2].reshape(data.shape[1], -1)
    stats = np.column_stack([data.mean(0), data.std(0, ddof=1)/np.sqrt(len(y)), bounds])
    labels = [(a, b, p, age) for a, b in (RHOS, RHOS[::-1], ('both', 'both'))
              for p in PATTERNS for age in (*AGES, 'all')]
    for label, row in zip(labels, stats, strict=True):
        writer.writerow([*label, *[f'{v:.12g}' for v in row]])


def sufficient(records):
    return np.concatenate([training_stats(n, r)[:, :2] for n, r in records])


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        def dataset(seeds):
            return batches(pool, seeds, scales, levels, training)
        train = sufficient(dataset(TRAIN))
        with open(sys.argv[2], 'w') as out:
            summarize(out, train, sufficient(dataset(CHECK)))
        report(sys.stdout, dataset(TEST), train)
