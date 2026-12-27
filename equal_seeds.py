"""Give each seed with positive rows equal weight within its gate group."""
import csv
import sys
from functools import partial

import numpy as np

from equal_rows import (BLOCK, bootstrap, ratios, read_high, read_policy, read_thresholds,
                        row_terms, run, simulate)

TEST = range(270700, 274796)
METRICS = ('seed_strong', 'seed_weak', 'seed_gap', 'row_strong', 'row_weak',
           'row_gap', 'seed_minus_row_gap')


def seed_terms(rows):
    total, count = rows[..., 4], rows[..., 1]
    present = count > 0
    mean = np.divide(total, count, out=np.zeros_like(total, dtype=float), where=present)
    # A missing group contributes neither a value nor a unit to its denominator.
    return np.stack([mean, present, total, count], axis=-1)


def estimates(sums):
    seed = ratios(sums[..., :2])
    row = ratios(sums[..., 2:])
    return np.concatenate([seed, row, seed[..., 2:]-row[..., 2:]], axis=-1)


def experiment(out, records, scale, *, high, policy, thresholds):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('incomplete evaluation sample')
    data = seed_terms(row_terms(records, scale, high, policy, thresholds, with_ratio=True))
    sums = data.sum(0)
    overlap = np.count_nonzero(data[:, :, 1].all(axis=1))
    values = estimates(sums)
    lo, hi = bootstrap(data, statistic=estimates)
    quarters = estimates(data.reshape(4, -1, 2, 4).sum(1))
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['metric', 'positive_rows', 'seeds_with_positive_rows', 'seeds_in_both',
                     'mean', 'lower', 'upper', 'quarter_1', 'quarter_2', 'quarter_3', 'quarter_4'])
    for j, name in enumerate(METRICS):
        stats = [int(sums[j, 3]), int(sums[j, 1]), overlap] if j < 2 else ['']*3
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
