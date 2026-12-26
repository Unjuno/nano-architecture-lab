"""Fit only on switchable choices and partition held-out prediction gains."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from shrink_read import (AGES, COUNT, PATTERNS, RHOS, SEEDS, TEST as PREVIOUS, TRAIN,
                         calibrate,
                         check_levels, coefficient, collect, contrasts, dataset, fit,
                         innovation, read_scales, read_tables, write_report)

TEST = range(64400, 65424)

METRICS = ('active', 'switchable', 'changed_mean', 'changed_all', 'vs_all', 'vs_mean',
           'vs_half', 'vs_swap', 'half_vs_mean', 'half_vs_unit',
           'half_mse_switch', 'half_mse_same', 'half_mse_total', 'half_mse_difference',
           'fit_mse_switch', 'fit_mse_same', 'fit_mse_total')


def switchable(mean, x):
    return (mean < 0) != (mean+x < 0)


def stats(n, record, beta):
    result = np.zeros((n, 2, 3))
    if record is not None:
        dest, terms = record
        x = innovation(beta, *terms[:4])
        mean, target = terms[4:6]
        moments = np.stack([x*(target-mean), x*x, np.ones_like(x)], axis=-1)
        for i, mask in enumerate((np.ones_like(x, bool), switchable(mean, x))):
            np.add.at(result[:, i], dest[:, 0], (moments*mask[..., None]).sum(0))
    return result


def train(out, records, beta):
    data = np.concatenate([stats(n, r, beta) for n, r in records])
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample', 'seeds', 'informative', 'series', 'unconstrained',
                     'multiplier', 'max_weight', 'loo_min', 'loo_max'])
    scales = []
    for name, block in zip(('all', 'switchable'), data.transpose(1, 0, 2), strict=True):
        raw, alpha = fit(block[:, :2])
        scales.append(alpha)
        total = block.sum(0)
        deleted = total-block
        if np.any(deleted[:, 1] <= 0):
            raise ValueError('need more informative seeds for leave-one-out')
        loo = np.clip(deleted[:, 0]/deleted[:, 1], 0., 1.)
        writer.writerow([name, len(block), np.count_nonzero(block[:, 1]), int(total[2]),
                         raw, alpha, block[:, 1].max()/total[1], loo.min(), loo.max()])
    return tuple(scales)


def compare(terms, beta, baseline, alpha):
    x = innovation(beta, *terms[:4])
    mean, target = terms[4:6]
    mask = switchable(mean, x)
    pred = mean+alpha*x
    half = mean+.5*x
    reference = mean+baseline*x
    def loss(a, b):
        return ((a < 0).astype(float)-(b < 0))*target
    def partition(a, b):
        delta = (a-target)**2-(b-target)**2
        return mask*delta, (~mask)*delta, delta
    change, same, total = partition(half, mean)
    return np.stack([np.ones_like(x), mask, (pred < 0) != (mean < 0),
                     (pred < 0) != (reference < 0), loss(pred, reference), loss(pred, mean),
                     loss(pred, half), loss(pred, pred[::-1]), loss(half, mean),
                     loss(half, mean+x), change, same, total, change-same,
                     *partition(pred, reference)], axis=-1).mean(0)


def aggregate(n, record, beta, baseline, alpha):
    y = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        np.add.at(y, (dest[:, 0], dest[:, 2]), compare(terms, beta, baseline, alpha))
    return y/(COUNT*len(RHOS)*len(AGES))


def report(out, records, beta, baseline, alpha):
    data = np.concatenate([aggregate(n, r, beta, baseline, alpha) for n, r in records])
    write_report(out, contrasts(data), METRICS)


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    with open(sys.argv[2]) as stream:
        beta = coefficient(stream)
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        records = dataset(pool, scales, levels, training, TRAIN)
        with open(sys.argv[3], 'w') as out:
            multipliers = train(out, records, beta)
        if len(sys.argv) > 4:
            prior = dataset(pool, scales, levels, training, PREVIOUS)
            with open(sys.argv[4], 'w') as out:
                report(out, prior, beta, *multipliers)
        report(sys.stdout, dataset(pool, scales, levels, training, TEST), beta, *multipliers)
