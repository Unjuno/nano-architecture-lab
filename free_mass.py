"""Unclipped quadratic weight per eligible row, including zero-weight rows."""
import csv
import sys
from functools import partial

import numpy as np

from free_displacement import (BLOCK, read_high, read_policy, read_thresholds, run,
                               simulate, split_terms, weighted_terms)

TEST = range(253500, 257596)
METRICS = ('mass_strong', 'mass_weak', 'mass_gap', 'displacement_gap',
           'mass_contribution', 'displacement_contribution', 'quadratic_gap')


def collect_terms(records, scale, high, policy, thresholds):
    weighted = weighted_terms(records, scale, high, policy, thresholds)
    free = split_terms(records, scale, high, policy, thresholds)['free']
    np.testing.assert_allclose(weighted[..., 0], free[..., 0], rtol=1e-10, atol=1e-20)
    return np.concatenate([weighted, free[..., 1:]], axis=-1)


def estimates(sums):
    quadratic, mass, rows = np.moveaxis(sums, -1, 0)
    if np.any(rows <= 0) or np.any(mass <= 0):
        raise ValueError('empty rows or weight in pooled group')
    m = mass/rows
    d = quadratic/mass
    dm = m[..., 0]-m[..., 1]
    dd = d[..., 0]-d[..., 1]
    # Symmetric decomposition of the difference of two products.
    return np.stack([m[..., 0], m[..., 1], dm, dd, dm*d.mean(-1), dd*m.mean(-1),
                     quadratic[..., 0]/rows[..., 0]-quadratic[..., 1]/rows[..., 1]], axis=-1)


def bootstrap(data, draws=20000):
    rng = np.random.default_rng(149)
    samples = np.empty((draws, len(METRICS)))
    for i in range(0, draws, 128):
        block = samples[i:i+128]
        ids = rng.integers(len(data), size=(len(block), len(data)))
        block[:] = estimates(data[ids].sum(1))
    return np.quantile(samples, [.025, .975], axis=0)


def experiment(out, records, scale, *, high, policy, thresholds):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('incomplete evaluation sample')
    data = collect_terms(records, scale, high, policy, thresholds)
    values = estimates(data.sum(0))
    lo, hi = bootstrap(data)
    quarters = estimates(data.reshape(4, -1, 2, 3).sum(1))
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['metric', 'rows', 'seeds_with_rows', 'seeds_with_mass', 'mean',
                     'lower', 'upper', 'quarter_1', 'quarter_2', 'quarter_3', 'quarter_4'])
    for j, name in enumerate(METRICS):
        stats = [int(data[:, j, 2].sum()), np.count_nonzero(data[:, j, 2]),
                 np.count_nonzero(data[:, j, 1])] if j < 2 else ['']*3
        writer.writerow([name, *stats, values[j], lo[j], hi[j], *quarters[:, j]])


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    report = partial(experiment, high=high, policy=policy, thresholds=thresholds)
    run(TEST, report, batch_size=BLOCK, evaluator=simulate)
