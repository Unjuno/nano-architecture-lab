"""Combine neighboring and state-projected signal estimates with shared read power."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from linear_read import (AGES, COUNT, PATTERNS, RHOS, SEEDS, calibrate, check_levels,
                         coefficient, collect, contrasts, dataset, predictions,
                         read_scales, read_tables, write_report)
from fit_neighbor import score
from shrink_read import fit

TRAIN = range(69200, 69712)
TEST = range(69800, 70824)

METRICS = ('active', 'disagree', 'changed_neighbor', 'changed_linear', 'vs_neighbor',
           'vs_linear', 'vs_mean', 'vs_half', 'vs_swap', 'linear_vs_neighbor',
           'half_vs_neighbor', 'half_vs_linear', 'mse_vs_neighbor', 'mse_vs_linear',
           'mse_vs_half', 'mse_vs_linear_disagree', 'mse_vs_linear_agree', 'regret')


def endpoints(terms, beta):
    _, neighbor = predictions(beta, *terms[:5])
    return neighbor, terms[6]


def stats(n, record, beta):
    result = np.zeros((n, len(PATTERNS), 2))
    if record is not None:
        dest, terms = record
        neighbor, linear = endpoints(terms, beta)
        x = linear-neighbor
        y = terms[5]-neighbor
        moments = np.stack([x*y, x*x], axis=-1).mean(0)
        np.add.at(result, (dest[:, 0], dest[:, 2]), moments)
    return result


def train(out, records, beta):
    data = np.concatenate([stats(n, r, beta) for n, r in records])
    pooled = data.sum(1)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample', 'seeds', 'beta', 'unconstrained', 'linear_weight',
                     'max_weight', 'loo_min', 'loo_max'])
    samples = [('all', pooled), *zip(PATTERNS, data.transpose(1, 0, 2), strict=True)]
    samples.extend((f'quarter_{i+1}', block) for i, block in enumerate(np.array_split(pooled, 4)))
    for name, block in samples:
        total = block.sum(0)
        deleted = total-block
        if np.any(deleted[:, 1] <= 0):
            raise ValueError('insufficient variation for seed deletion')
        loo = np.clip(deleted[:, 0]/deleted[:, 1], 0., 1.)
        writer.writerow([name, len(block), beta, *fit(block), block[:, 1].max()/total[1],
                         loo.min(), loo.max()])
    return fit(pooled)[1]


def compare(terms, beta, alpha):
    neighbor, linear = endpoints(terms, beta)
    mean, target = terms[4:6]
    blend = score(neighbor, linear, alpha)
    half = score(neighbor, linear, .5)
    disagree = (neighbor < 0) != (linear < 0)
    def loss(a, b):
        return ((a < 0).astype(float)-(b < 0))*target
    def mse(b):
        return (blend-target)**2-(b-target)**2
    delta = mse(linear)
    return np.stack([np.ones_like(blend), disagree, (blend < 0) != (neighbor < 0),
                     (blend < 0) != (linear < 0), loss(blend, neighbor), loss(blend, linear),
                     loss(blend, mean), loss(blend, half), loss(blend, blend[::-1]),
                     loss(linear, neighbor), loss(half, neighbor), loss(half, linear),
                     mse(neighbor), delta, mse(half), delta*disagree, delta*(~disagree),
                     loss(blend, target)], axis=-1).mean(0)


def aggregate(n, record, beta, alpha):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        np.add.at(result, (dest[:, 0], dest[:, 2]), compare(terms, beta, alpha))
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
        report(sys.stdout, dataset(pool, scales, levels, training, TEST), beta, alpha)
