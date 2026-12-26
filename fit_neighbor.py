"""Fit one neighbor coefficient on paired readouts and validate on untouched seeds."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from neighbor_read import (AGES, COUNT, PATTERNS, RHOS, SEEDS, calibrate, check_levels,
                           collect, intervals, read_scales, read_tables, sample, simulate)

TRAIN = range(57600, 58112)
TEST = range(58200, 58712)
GRID = np.array([0., .25, -.25, .5, -.5, 1., -1., 2., -2., 4., -4., 8., -8.])
FIELDS = ('active', 'strong', 'changed_power', 'changed_fixed', 'vs_power', 'vs_fixed',
          'vs_swap', 'vs_full', 'vs_none', 'mse_vs_power', 'mse_vs_fixed')


def score(base, forward, beta):
    # Preserve the original classifications exactly at both reference coefficients.
    if beta == 0:
        return base
    if beta == 1:
        return forward
    return base+beta*(forward-base)


def losses(linear, q):
    return .75*linear+.75**2*q, 1.5*linear+2.25*q


def training_stats(n, record):
    """Per-seed normal equations and grid risks, with paired draws kept together."""
    y = np.zeros((n, 2+len(GRID)))
    if record is not None:
        dest, (base, forward, _, linear, q, _) = record
        weak, strong = losses(linear, q)
        def diff(x):
            return x[0]-x[1]
        x = diff(forward-base)
        target = diff(strong-weak-base)
        risk = [np.where(score(base, forward, b) < 0, strong, weak).mean(0) for b in GRID]
        np.add.at(y, dest[:, 0], np.column_stack([x*target, x*x, *risk]))
    return y/(2*len(PATTERNS)*len(AGES)*COUNT)


def fit(stats):
    cross, square, *risks = stats.sum(0)
    return {'paired': cross/square if square else 0., 'grid': GRID[np.argmin(risks)]}


def coefficients(out, stats):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['training', 'seeds', 'paired', 'grid', 'max_weight',
                     'leave_one_out_min', 'leave_one_out_max', 'sign_flips'])
    rows = [('all', stats), *[(f'quarter_{i+1}', block)
                              for i, block in enumerate(np.array_split(stats, 4))]]
    for key, block in rows:
        total = block.sum(0)
        removed = total-block
        loo = np.divide(removed[:, 0], removed[:, 1], out=np.zeros(len(block)),
                        where=removed[:, 1] > 0)
        share = block[:, 1].max()/total[1] if total[1] else 0.
        writer.writerow([key, len(block), *fit(block).values(), share,
                         loo.min(), loo.max(), (loo*total[0] < 0).sum()])


def compare(beta, base, forward, backward, linear, q, full):
    weak, strong = losses(linear, q)
    prediction = score(base, forward, beta)
    flag = prediction < 0
    chosen = np.where(flag, strong, weak)
    def error(y):
        residual = y-(strong-weak)
        return (residual[0]-residual[1])**2
    def vs(other):
        return (chosen-np.where(other, strong, weak)).mean(0)
    return np.stack([np.ones_like(full[0]), flag.mean(0), (flag != (base < 0)).mean(0),
                     (flag != (forward < 0)).mean(0), vs(base < 0), vs(forward < 0),
                     vs(flag[::-1]), (chosen-full).mean(0), chosen.mean(0),
                     error(prediction)-error(base), error(prediction)-error(forward)], axis=-1)


def aggregate(n, record, beta):
    y = np.zeros((n, 2, len(PATTERNS), len(AGES), len(FIELDS)))
    if record is not None:
        dest, terms = record
        np.add.at(y, tuple(dest.T), compare(beta, *terms))
    return y/COUNT


def report(out, batches, models):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['method', 'beta', 'before', 'after', 'pattern', 'age', *FIELDS,
                     *[k+'_se' for k in FIELDS],
                     *[k+s for k in FIELDS[4:] for s in ('_lower', '_upper')]])
    labels = [(a, b, p, age) for a, b in (RHOS, RHOS[::-1], ('both', 'both'))
              for p in PATTERNS for age in (*AGES, 'all')]
    for method, beta in models.items():
        y = np.concatenate([aggregate(n, record, beta) for n, record in batches])
        both = np.concatenate([y, y.mean(1, keepdims=True)], axis=1)
        grouped = np.concatenate([both, both.mean(3, keepdims=True)], axis=3)
        data = grouped.reshape(len(y), -1, len(FIELDS))
        bounds = intervals(data[..., 4:].reshape(len(y), -1))[:, :2].reshape(data.shape[1], -1)
        stats = np.column_stack([data.mean(0), data.std(0, ddof=1)/np.sqrt(len(y)), bounds])
        for label, row in zip(labels, stats, strict=True):
            writer.writerow([method, beta, *label, *[f'{v:.12g}' for v in row]])


def batches(pool, seeds, scales, levels, training):
    chunks = [seeds[i:i+6] for i in range(0, len(seeds), 6)]
    records = pool.starmap(sample, [(s, scales, levels, training, simulate) for s in chunks])
    return [(len(s), r) for s, r in zip(chunks, records, strict=True)]


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        train = batches(pool, TRAIN, scales, levels, training)
        stats = np.concatenate([training_stats(n, r) for n, r in train])
        models = fit(stats)
        with open(sys.argv[2], 'w') as out:
            coefficients(out, stats)
        report(sys.stdout, batches(pool, TEST, scales, levels, training), models)
