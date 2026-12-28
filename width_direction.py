"""Test the initial loss derivative toward the predicted continuous optimum."""
import sys
from functools import partial

import numpy as np

from continuous_width import (BLOCK, allocate, observations, optimize, read_high,
                              read_policy, read_thresholds, report, run, scores, simulate)

TEST = range(569200, 577392)
METRICS = ('actual_slope', 'predicted_slope', 'actual_minus_predicted',
           'curvature', 'full_change', 'changed', 'descending')


def policies(values, threshold, linear, quadratic):
    assigned, skip = allocate(values, threshold)
    old = np.where(skip, 0., assigned)
    p, q = values[2:]
    delta = optimize(old, p, q)-old
    # Use the same numerical no-change criterion as experiment 194.
    if np.max(np.abs(delta/2)) <= 1e-12:
        return (0., 0., 0., 0., 0., 0, 0)
    actual = np.mean(delta*(linear+2*quadratic*old))
    predicted = np.mean(delta*(p+2*q*old))
    curvature = 2*np.mean(quadratic*delta**2)
    return (actual, predicted, actual-predicted, curvature,
            actual+curvature/2, 1, int(actual < 0))


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    step = 1-(policy[1]+policy[2][1])/2
    score_fn = partial(scores, scale=scale, high=high, step=step)
    rows = list(observations(records, scale, high, policy, thresholds, TEST,
                             evaluate=policies, score_fn=score_fn, include_draw=True))
    report(out, pairs_out, rows, len(TEST), METRICS, 195)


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
