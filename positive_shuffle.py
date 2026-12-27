"""Permute only retained positive reductions while keeping the affected rows fixed."""
import sys
from functools import partial

import numpy as np

from skip_assignment import (BLOCK, allocate, observations, read_high, read_policy,
                             read_thresholds, report, run, scores, simulate)

TEST = range(518800, 526992)
METRICS = ('skip_minus_positive', 'skip', 'positive', 'shuffle',
           'positive_minus_shuffle', 'distinct', 'retained_rows')


def compare(widths, linear, quadratic):
    active = widths > 0
    retained = widths[active]
    distinct = np.unique(retained).size >= 2
    reduced = np.mean(linear*widths+quadratic*widths**2)
    shuffled = linear.mean()*widths.mean()+quadratic.mean()*np.mean(widths**2)
    positive = reduced
    if distinct:
        # Inactive rows contribute zero but stay in the seed mean.
        positive = (linear[active].sum()*retained.mean()
                    + quadratic[active].sum()*np.mean(retained**2))/len(widths)
    return (reduced-positive, reduced, positive, shuffled, positive-shuffled,
            int(distinct), len(retained))


def policies(values, threshold, linear, quadratic):
    assigned, skip = allocate(values, threshold)
    return compare(np.where(skip, 0., assigned), linear, quadratic)


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    step = 1-(policy[1]+policy[2][1])/2
    score_fn = partial(scores, scale=scale, high=high, step=step)
    rows = list(observations(records, scale, high, policy, thresholds, TEST,
                             evaluate=policies, score_fn=score_fn, include_draw=True))
    report(out, pairs_out, rows, len(TEST), METRICS, 189)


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
