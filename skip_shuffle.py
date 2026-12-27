"""Compare retained reductions with uniform permutations including all zeros."""
import sys
from functools import partial

import numpy as np

from skip_assignment import (BLOCK, allocate, observations, read_high, read_policy,
                             read_thresholds, report, run, scores, simulate)

TEST = range(510400, 518592)
METRICS = ('skip_minus_shuffle', 'skip', 'shuffle', 'active', 'retained_rows',
           'retained_width', 'linear_gap', 'quadratic_gap')


def policies(values, threshold, linear, quadratic):
    assigned, skip = allocate(values, threshold)
    widths = np.where(skip, 0., assigned)
    second = widths**2
    reduced = np.mean(linear*widths+quadratic*second)
    # Every row receives each width equally often across all permutations.
    shuffled = linear.mean()*widths.mean()+quadratic.mean()*second.mean()
    retained = np.count_nonzero(widths > 0)
    return (reduced-shuffled, reduced, shuffled, int(retained > 0), retained,
            widths.sum(), np.mean(linear*(widths-widths.mean())),
            np.mean(quadratic*(second-second.mean())))


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    step = 1-(policy[1]+policy[2][1])/2
    score_fn = partial(scores, scale=scale, high=high, step=step)
    rows = list(observations(records, scale, high, policy, thresholds, TEST,
                             evaluate=policies, score_fn=score_fn, include_draw=True))
    report(out, pairs_out, rows, len(TEST), METRICS, 188)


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
