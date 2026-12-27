"""Reverse the frozen first-window gate decision on independent seeds."""
import csv
import sys
from functools import partial

import numpy as np

import prefix_gate as prefix
from gate_shrink import BLOCK, evaluate_records, read_high, read_policy, run

TEST = range(163400, 167496)
METRICS = (*prefix.METRICS, 'both', 'neither', 'both_vs_129', 'neither_vs_131')


def read_thresholds(stream):
    rows = list(csv.DictReader(stream))
    thresholds = []
    for window in prefix.WINDOWS:
        value, = [float(row['median']) for row in rows if row['window'] == window]
        if not np.isfinite(value) or value < 0:
            raise ValueError('invalid gate threshold')
        thresholds.append(value)
    return np.array(thresholds)


def compare(dest, terms, scale, high, policy, thresholds):
    data = prefix.compare(dest, terms, scale, high, policy, thresholds, select_low=True)
    m = dict(zip(prefix.METRICS, data.T, strict=True))
    whole, first, _ = terms[-1] > thresholds[:, None]
    both = whole & ~first
    neither = ~whole & first
    return np.column_stack([data, both*m['steep'], neither*m['steep'],
                            both*m['vs_129'], neither*m['vs_131']])


def experiment(out, records, scale, *, high, policy, thresholds):
    evaluate_records(out, records, scale, high, policy, thresholds, TEST, compare, METRICS)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    report = partial(experiment, high=high, policy=policy, thresholds=thresholds)
    run(TEST, report, batch_size=BLOCK, with_windows=True)
