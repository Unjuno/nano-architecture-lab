"""Compare gate-group means within seeds represented in both groups."""
import csv
import sys
from functools import partial

import numpy as np

from equal_seeds import (BLOCK, read_high, read_policy, read_thresholds, row_terms,
                         run, seed_terms, simulate)
from pulse_groups import bootstrap

TEST = range(275000, 279096)


def paired(rows):
    data = seed_terms(rows)
    common = data[data[:, :, 1].all(axis=1)]
    if len(common) < 2:
        raise ValueError('need at least two common seeds')
    return common


def report(out, rows):
    common = paired(rows)
    strong, weak = common[:, :, 0].T
    values = np.column_stack([strong, weak, strong-weak])
    # Both denominators are one per retained seed, so this resamples paired means.
    lo, hi = bootstrap(common[..., :2])
    omitted = (values.sum(0)-values)/(len(values)-1)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['metric', 'eligible_seeds', 'common_seeds', 'rows_in_common',
                     'mean', 'lower', 'upper', 'median', 'positive', 'zero',
                     'leave_one_out_min', 'leave_one_out_max'])
    for j, name in enumerate(('strong', 'weak', 'paired_gap')):
        eligible = np.count_nonzero(rows[:, j, 1]) if j < 2 else ''
        count = int(common[:, j, 3].sum()) if j < 2 else ''
        v = values[:, j]
        writer.writerow([name, eligible, len(common), count, v.mean(), lo[j], hi[j],
                         np.median(v), np.count_nonzero(v > 0), np.count_nonzero(v == 0),
                         omitted[:, j].min(), omitted[:, j].max()])


def experiment(out, records, scale, *, high, policy, thresholds):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('incomplete evaluation sample')
    report(out, row_terms(records, scale, high, policy, thresholds, with_ratio=True))


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    report = partial(experiment, high=high, policy=policy, thresholds=thresholds)
    run(TEST, report, batch_size=BLOCK, evaluator=simulate)
