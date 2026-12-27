"""Spread the same total reduction in H across all eligible rows per seed."""
import sys
from functools import partial

import numpy as np

from gate_budget import (BLOCK, collect, policies as subset_policies, read_high, read_policy,
                         read_thresholds, report, run, simulate)

TEST = range(350800, 358992)
METRICS = ('gate_minus_uniform', 'gate', 'uniform', 'random_minus_uniform',
           'gate_minus_random', 'linear_gap', 'quadratic_gap')


def policies(data):
    subset_gap, gate, random, linear_gap, quadratic_gap = subset_policies(data).T
    total = data[:, :, 2].sum(1)
    p = data[:, 0, 2]/total
    linear, quadratic = (data[:, :, :2].sum(1)/total[:, None]).T
    uniform = p*linear+p**2*quadratic
    # Random routing applies a full step with probability p. Only curvature differs.
    saving = p*(1-p)*quadratic
    tolerance = 16*np.finfo(float).eps*p*(abs(linear)+abs(quadratic))
    if not np.all(abs(random-uniform-saving) <= tolerance):
        raise ArithmeticError("quadratic identity failed")
    return np.column_stack([gate-uniform, gate, uniform, saving, subset_gap,
                            linear_gap, quadratic_gap+saving])


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    data = collect(records, scale, high, policy, thresholds)
    report(out, pairs_out, data, TEST, evaluate=policies, metrics=METRICS)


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
