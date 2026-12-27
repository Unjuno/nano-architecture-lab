"""Equalize retained positive widths at fixed support and total reduction."""
import sys
from functools import partial

import numpy as np

from positive_shuffle import (BLOCK, allocate, compare, observations, read_high,
                              read_policy, read_thresholds, report, run, scores, simulate)

TEST = range(527200, 535392)
METRICS = ('equal_minus_skip', 'equal', 'skip', 'positive', 'equal_minus_positive',
           'linear_gap', 'quadratic_gap', 'distinct', 'retained_rows')


def equalize(widths):
    active = widths > 0
    result = np.array(widths, dtype=float)
    if np.unique(widths[active]).size > 1:
        result[active] = widths[active].mean()
    return result


def policies(values, threshold, linear, quadratic):
    assigned, skip = allocate(values, threshold)
    widths = np.where(skip, 0., assigned)
    _, reduced, positive, _, _, distinct, count = compare(widths, linear, quadratic)
    uniform = equalize(widths)
    equal = np.mean(linear*uniform+quadratic*uniform**2)
    first = np.mean(linear*(uniform-widths))
    second = np.mean(quadratic*(uniform**2-widths**2))
    return (equal-reduced, equal, reduced, positive, equal-positive,
            first, second, distinct, count)


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out,
               seeds=TEST, rng_seed=190):
    if len(seeds) != 8192 or sum(n for n, _ in records) != len(seeds):
        raise ValueError('expected exactly 8192 evaluation seeds')
    step = 1-(policy[1]+policy[2][1])/2
    score_fn = partial(scores, scale=scale, high=high, step=step)
    rows = list(observations(records, scale, high, policy, thresholds, seeds,
                             evaluate=policies, score_fn=score_fn, include_draw=True))
    report(out, pairs_out, rows, len(seeds), METRICS, rng_seed)


def main(seeds, rng_seed):
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    with open(sys.argv[7], 'w', newline='') as pairs_out:
        reporter = partial(experiment, high=high, policy=policy, thresholds=thresholds,
                           pairs_out=pairs_out, seeds=seeds, rng_seed=rng_seed)
        run(seeds, reporter, batch_size=BLOCK, evaluator=simulate)


if __name__ == '__main__':
    main(TEST, 190)
