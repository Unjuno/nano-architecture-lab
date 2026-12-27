"""Compare equally weighted positive rows with pooled block weighting."""
import csv
import sys
from functools import partial

import numpy as np

from free_coefficient import (BLOCK, bootstrap, ratios, read_high, read_policy, read_thresholds,
                              row_terms, run, simulate)

TEST = range(266400, 270496)
METRICS = ('equal_strong', 'equal_weak', 'equal_gap', 'pooled_strong', 'pooled_weak',
           'pooled_gap', 'equal_minus_pooled_gap')


def estimates(sums):
    equal = ratios(sums[..., [4, 1]])
    pooled = ratios(sums[..., [0, 3]])
    return np.concatenate([equal, pooled, equal[..., 2:]-pooled[..., 2:]], axis=-1)


def experiment(out, records, scale, *, high, policy, thresholds):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('incomplete evaluation sample')
    data = row_terms(records, scale, high, policy, thresholds, with_ratio=True)
    sums = data.sum(0)
    values = estimates(sums)
    lo, hi = bootstrap(data, statistic=estimates)
    quarters = estimates(data.reshape(4, -1, 2, 5).sum(1))
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['metric', 'positive_rows', 'seeds_with_positive_rows', 'mean',
                     'lower', 'upper', 'quarter_1', 'quarter_2', 'quarter_3', 'quarter_4'])
    for j, name in enumerate(METRICS):
        stats = [int(sums[j, 1]), np.count_nonzero(data[:, j, 1])] if j < 2 else ['', '']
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
