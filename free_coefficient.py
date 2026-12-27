"""Separate weighted quadratic coefficient and free block weight on positive rows."""
import csv
import sys
from functools import partial

import numpy as np

from positive_mass import (BLOCK, read_high, read_policy, read_thresholds, row_terms,
                           run, simulate)
from pulse_groups import estimates as ratios

TEST = range(262100, 266196)
METRICS = ('coefficient_strong', 'coefficient_weak', 'coefficient_gap',
           'weight_strong', 'weight_weak', 'weight_gap', 'coefficient_contribution',
           'weight_contribution', 'conditional_gap')


def estimates(sums):
    coefficient = ratios(sums[..., [0, 3]])
    weight = ratios(sums[..., [3, 1]])
    effects = np.stack([coefficient[..., 2]*weight[..., :2].mean(-1),
                        weight[..., 2]*coefficient[..., :2].mean(-1),
                        ratios(sums[..., :2])[..., 2]], axis=-1)
    return np.concatenate([coefficient, weight, effects], axis=-1)


def bootstrap(data, draws=20000, *, statistic=estimates):
    rng = np.random.default_rng(149)
    samples = np.empty((draws, statistic(data.sum(0)).size))
    for i in range(0, draws, 128):
        block = samples[i:i+128]
        ids = rng.integers(len(data), size=(len(block), len(data)))
        block[:] = statistic(data[ids].sum(1))
    return np.quantile(samples, [.025, .975], axis=0)


def experiment(out, records, scale, *, high, policy, thresholds):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('incomplete evaluation sample')
    data = row_terms(records, scale, high, policy, thresholds, with_weight=True)
    sums = data.sum(0)
    values = estimates(sums)
    lo, hi = bootstrap(data)
    quarters = estimates(data.reshape(4, -1, 2, 4).sum(1))
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['metric', 'positive_rows', 'seeds_with_positive_rows', 'weight_sum',
                     'mean', 'lower', 'upper', 'quarter_1', 'quarter_2', 'quarter_3', 'quarter_4'])
    for j, name in enumerate(METRICS):
        stats = [int(sums[j, 1]), np.count_nonzero(data[:, j, 1]), sums[j, 3]] if j < 2 else ['']*3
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
