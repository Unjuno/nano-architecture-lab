"""Compare group-specific and shared seed eligibility on the same draws."""
import csv
import sys
from functools import partial

import numpy as np

from equal_seeds import (BLOCK, bootstrap, ratios, read_high, read_policy, read_thresholds,
                         row_terms, run, seed_terms, simulate)

TEST = range(279300, 283396)
METRICS = ('eligible_strong', 'eligible_weak', 'eligible_gap',
           'common_strong', 'common_weak', 'common_gap',
           'strong_change', 'weak_change', 'eligible_minus_common_gap')


def selection_terms(rows):
    eligible = seed_terms(rows)[..., :2]
    both = eligible[:, :, 1].all(axis=1)
    # Retain every seed so a resampled index has the same multiplicity in both methods.
    return np.concatenate([eligible, eligible*both[:, None, None]], axis=-1)


def estimates(sums):
    eligible = ratios(sums[..., :2])
    common = ratios(sums[..., 2:])
    return np.concatenate([eligible, common, eligible-common], axis=-1)


def experiment(out, records, scale, *, high, policy, thresholds):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('incomplete evaluation sample')
    data = selection_terms(row_terms(records, scale, high, policy, thresholds, with_ratio=True))
    sums = data.sum(0)
    values = estimates(sums)
    lo, hi = bootstrap(data, statistic=estimates)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['metric', 'seeds', 'mean', 'lower', 'upper'])
    for j, name in enumerate(METRICS):
        count = int(sums[j % 3, 1 if j < 3 else 3]) if j in (0, 1, 3, 4) else ''
        writer.writerow([name, count, values[j], lo[j], hi[j]])


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    report = partial(experiment, high=high, policy=policy, thresholds=thresholds)
    run(TEST, report, batch_size=BLOCK, evaluator=simulate)
