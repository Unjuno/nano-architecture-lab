"""Allocate fixed reductions by the sum of gate and key-change midranks."""
import sys
from functools import partial

import numpy as np

from key_rank import (BLOCK, observations, read_high, read_policy, read_thresholds,
                      report, run, scores, simulate)
from reverse_rank import fractions, reverse_moments

TEST = range(409600, 417792)
METRICS = ('joint_minus_shuffle', 'joint', 'shuffle', 'full', 'key',
           'joint_minus_full', 'joint_minus_key', 'linear_gap', 'quadratic_gap')


def rank_sum(values):
    if not np.isfinite(values).all():
        raise ValueError('need finite scores')
    # Each signed win count is twice the midrank minus n+1.
    return np.sign(values[:, :, None]-values[:, None, :]).sum(axis=(0, 2))


def policies(values, threshold, linear, quadratic):
    gate, change = values
    widths, _ = fractions(gate, threshold)
    first, second = reverse_moments(rank_sum(values), widths)
    joint = np.mean(first*linear+second*quadratic)
    shuffled = widths.mean()*linear.mean()+np.mean(widths**2)*quadratic.mean()

    def loss(order):
        a, b = reverse_moments(order, widths)
        return np.mean(a*linear+b*quadratic)

    full, key = loss(gate), loss(change)
    return (joint-shuffled, joint, shuffled, full, key, joint-full, joint-key,
            np.mean((first-widths.mean())*linear),
            np.mean((second-np.mean(widths**2))*quadratic))


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    rows = list(observations(records, scale, high, policy, thresholds, TEST,
                             evaluate=policies, score_fn=scores))
    report(out, pairs_out, rows, len(TEST), METRICS, 176)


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
