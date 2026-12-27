"""Absolute normalized loss changes before averaging positive rows."""
import sys
from functools import partial

import numpy as np

from paired_output_loss import (BLOCK, collect, read_high, read_policy, read_thresholds,
                                report, run, simulate)

TEST = range(325600, 333792)
TERMS = ('absolute', 'worsening', 'improvement')


def magnitudes(linear, quadratic):
    # Split the net row change before adding redraws, keeping zero changes in the count.
    delta = linear+quadratic
    return np.maximum(delta, 0.), np.maximum(-delta, 0.)


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    data = collect(records, scale, high, policy, thresholds, transform=magnitudes)
    report(out, pairs_out, data, TEST, terms=TERMS)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    with open(sys.argv[7], 'w', newline='') as pairs_out:
        reporter = partial(experiment, high=high, policy=policy, thresholds=thresholds,
                           pairs_out=pairs_out)
        run(TEST, reporter, batch_size=BLOCK, evaluator=simulate)
