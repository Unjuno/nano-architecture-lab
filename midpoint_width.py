"""Move halfway toward predicted optimal widths while preserving positive rows."""
import sys
from functools import partial

import numpy as np

from continuous_width import (BLOCK, allocate, observations, optimize, read_high,
                              read_policy, read_thresholds, report, run, scores, simulate)

TEST = range(560800, 568992)
METRICS = ('midpoint_minus_skip', 'midpoint', 'skip', 'continuous',
           'midpoint_minus_continuous', 'linear_gap', 'quadratic_gap', 'changed')


def policies(values, threshold, linear, quadratic):
    assigned, skip = allocate(values, threshold)
    old = np.where(skip, 0., assigned)
    new = optimize(old, *values[2:])
    mid = (old+new)/2

    def loss(t):
        return np.mean(linear*t+quadratic*t**2)

    midpoint, reduced, continuous = map(loss, (mid, old, new))
    first = np.mean(linear*(mid-old))
    second = np.mean(quadratic*(mid**2-old**2))
    changed = not np.allclose(mid, old, rtol=0, atol=1e-12)
    return (midpoint-reduced, midpoint, reduced, continuous,
            midpoint-continuous, first, second, int(changed))


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    step = 1-(policy[1]+policy[2][1])/2
    score_fn = partial(scores, scale=scale, high=high, step=step)
    rows = list(observations(records, scale, high, policy, thresholds, TEST,
                             evaluate=policies, score_fn=score_fn, include_draw=True))
    report(out, pairs_out, rows, len(TEST), METRICS, 194)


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
