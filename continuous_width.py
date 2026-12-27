"""Minimize predicted loss at fixed total width on previously retained rows."""
import sys
from functools import partial

import numpy as np

from equal_retained import (BLOCK, allocate, equalize, observations, read_high,
                            read_policy, read_thresholds, report, run, scores, simulate)

TEST = range(544000, 552192)
METRICS = ('continuous_minus_skip', 'continuous', 'skip', 'equal',
           'continuous_minus_equal', 'zeroed_rows', 'retained_rows', 'forecast_gap')


def optimize(widths, p, q):
    if (not np.isfinite([widths, p, q]).all() or np.any(q < 0)
            or np.any((widths < 0) | (widths > 1))):
        raise ValueError('need finite bounded widths and convex costs')
    result = widths.astype(float, copy=True)
    active = widths > 0
    if active.sum() < 2 or np.all(widths[active] == 1):
        return result
    total = widths[active].sum()
    # Avoid phantom positive rows from roundoff when rank widths sum to an integer.
    if abs(total-round(total)) <= 4*np.spacing(total):
        total = round(total)
    p, q = p[active], q[active]
    # At common marginal cost m, widths vary linearly between breakpoints.
    # For q=0, equal sharing at the jump resolves ties deterministically.
    previous = np.zeros_like(p, dtype=float)
    for m in np.unique(np.r_[p, p+2*q]):
        left = np.divide(m-p, 2*q, out=(p < m).astype(float), where=q > 0)
        left = np.where((q > 0) & (m >= p+2*q), 1., np.clip(left, 0., 1.))
        right = np.where((q == 0) & (p == m), 1., left)
        for current in (left, right):
            if current.sum() >= total:
                ratio = (total-previous.sum())/(current.sum()-previous.sum())
                result[active] = previous+ratio*(current-previous)
                return result
            previous = current
    raise ArithmeticError('failed to bracket total width')


def policies(values, threshold, linear, quadratic):
    assigned, skip = allocate(values, threshold)
    old = np.where(skip, 0., assigned)
    p, q = values[2:]
    new = optimize(old, p, q)

    def loss(t):
        return np.mean(linear*t+quadratic*t**2)

    continuous, reduced, equal = map(loss, (new, old, equalize(old)))
    forecast = np.mean((new-old)*(p+q*(new+old)))
    return (continuous-reduced, continuous, reduced, equal, continuous-equal,
            int(np.sum((old > 0) & (new == 0))), int(np.sum(old > 0)), forecast)


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out,
               seeds=TEST, rng_seed=192):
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
    main(TEST, 192)
