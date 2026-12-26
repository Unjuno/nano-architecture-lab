"""Fit a bounded multiplier for the centered innovation, then test frozen decisions."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from centered_read import (AGES, COUNT, PATTERNS, RHOS, SEEDS, calibrate, check_levels,
                           coefficient, collect, dataset, read_scales,
                           read_tables, score)
from replicate_read import contrasts, write_report

TRAIN = range(62600, 63112)
TEST = range(63200, 64224)

METRICS = ('active', 'strong', 'changed_mean', 'changed_unit', 'vs_mean', 'vs_unit',
           'vs_swap', 'unit_vs_mean', 'mse_vs_mean', 'mse_vs_unit', 'switch_cost',
           'estimated_vs_mean', 'regret')


def innovation(beta, base, forward, avg_base, avg_forward):
    return score(base, forward, beta)-score(avg_base, avg_forward, beta)


def sufficient(n, record, beta):
    stats = np.zeros((n, 2))
    if record is not None:
        dest, terms = record
        x = innovation(beta, *terms[:4])
        mean, target = terms[4:6]
        moments = np.stack([x*(target-mean), x*x], axis=-1).mean(0)
        np.add.at(stats, dest[:, 0], moments)
    return stats


def fit(stats):
    cross, square = stats.sum(0)
    if square <= 0:
        raise ValueError('no variation in centered read scores')
    raw = cross/square
    return raw, np.clip(raw, 0., 1.)


def train(out, records, beta):
    stats = np.concatenate([sufficient(n, r, beta) for n, r in records])
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample', 'seeds', 'beta', 'unconstrained', 'multiplier',
                     'max_weight', 'loo_min', 'loo_max'])
    alpha = fit(stats)[1]
    for name, block in [('all', stats), *[(f'quarter_{i+1}', x)
                                          for i, x in enumerate(np.array_split(stats, 4))]]:
        total = block.sum(0)
        deleted = total-block
        if np.any(deleted[:, 1] <= 0):
            raise ValueError('insufficient informative seeds for deletion diagnostic')
        loo = np.clip(deleted[:, 0]/deleted[:, 1], 0., 1.)
        writer.writerow([name, len(block), beta, *fit(block), block[:, 1].max()/total[1],
                         loo.min(), loo.max()])
    return alpha


def compare(beta, alpha, terms):
    x = innovation(beta, *terms[:4])
    mean, target = terms[4:6]
    prediction = mean+alpha*x
    unit = mean+x
    flag = prediction < 0
    def vs(other):
        return (flag.astype(float)-(other < 0))*target
    def mse(other):
        return (prediction-target)**2-(other-target)**2
    cost = abs(mean)*(flag != (mean < 0))
    swap = vs(prediction[::-1])
    return np.stack([np.ones_like(x), flag, flag != (mean < 0), flag != (unit < 0),
                     vs(mean), vs(unit), swap, vs(mean)-vs(unit), mse(mean), mse(unit),
                     cost, swap+cost, vs(target)], axis=-1).mean(0)


def aggregate(n, record, beta, alpha):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        np.add.at(result, (dest[:, 0], dest[:, 2]), compare(beta, alpha, terms))
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records, beta, alpha):
    data = np.concatenate([aggregate(n, r, beta, alpha) for n, r in records])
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
            alpha = train(out, records, beta)
        held_out = dataset(pool, scales, levels, training, TEST)
        report(sys.stdout, held_out, beta, alpha)
        with open(sys.argv[4], 'w') as out:
            report(out, held_out, beta, .5)
