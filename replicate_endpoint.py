"""Replicate the frozen endpoint policy with six simultaneous comparisons."""
import sys
from functools import partial

import numpy as np

import gate_endpoint as prior
from gate_shrink import BLOCK, RHOS, evaluate_records, read_high, read_policy, run
from low_prefix import read_thresholds

TEST = range(193500, 197596)
PRIMARY = ('vs_129', 'vs_138', 'vs_weak_only')
DIRECTIONS = ('decrease', 'increase')
DIAGNOSTICS = (*PRIMARY, 'steep', 'strong')
METRICS = (*prior.METRICS, *(f'{d}_{k}' for d in DIRECTIONS for k in DIAGNOSTICS))


def compare(dest, terms, scale, high, policy, thresholds):
    values = prior.compare(dest, terms, scale, high, policy, thresholds)
    if RHOS != (.98, .93) or not np.isin(dest[:, 1], [0, 1]).all():
        raise ValueError('expected the two fixed cosine directions')
    # The shared reducer averages over both directions. Undo that factor only
    # for direction-specific means, keeping inactive trajectories in the denominator.
    diagnostic = values[:, [prior.METRICS.index(k) for k in DIAGNOSTICS]]
    parts = [2*diagnostic*(dest[:, 1:2] == i) for i in range(len(DIRECTIONS))]
    return np.column_stack([values, *parts])


def experiment(out, records, scale, *, high, policy, thresholds):
    evaluate_records(out, records, scale, high, policy, thresholds, TEST, compare, METRICS,
                     primary=PRIMARY)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    report = partial(experiment, high=high, policy=policy, thresholds=thresholds)
    run(TEST, report, batch_size=BLOCK, with_windows=True)
