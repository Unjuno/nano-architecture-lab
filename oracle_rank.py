"""Measure hindsight headroom for permuting a fixed set of output reductions."""
import sys
from functools import partial

import numpy as np

from joint_rank import (BLOCK, fractions, observations, policies as joint_policies,
                        read_high, read_policy, read_thresholds, report, run,
                        scores, simulate)

TEST = range(418000, 426192)
METRICS = ('optimal_minus_shuffle', 'optimal', 'shuffle', 'joint', 'joint_minus_optimal')


def assignment(cost):
    """Hungarian algorithm. Return the column assigned to each row."""
    cost = np.asarray(cost, dtype=float)
    n = len(cost)
    if not n or cost.shape != (n, n) or not np.isfinite(cost).all():
        raise ValueError('expected a finite nonempty square cost matrix')
    u, v = np.zeros((2, n+1))
    owner = np.zeros(n+1, dtype=int)
    parent = np.zeros_like(owner)
    for row in range(1, n+1):
        # Auxiliary column zero starts an alternating path from the new row.
        owner[0] = row
        j = 0
        slack = np.full(n+1, np.inf)
        used = np.zeros(n+1, dtype=bool)
        while owner[j]:
            used[j] = True
            i = owner[j]
            free = np.flatnonzero(~used)
            reduced = cost[i-1, free-1]-u[i]-v[free]
            better = reduced < slack[free]
            parent[free[better]] = j
            slack[free[better]] = reduced[better]
            j = free[np.argmin(slack[free])]
            delta = slack[j]
            u[owner[used]] += delta
            v[used] -= delta
            slack[free] -= delta
        while j:
            owner[j] = owner[parent[j]]
            j = parent[j]
    return np.argsort(owner[1:])


def policies(values, threshold, linear, quadratic):
    widths, _ = fractions(values[0], threshold)
    cost = linear[:, None]*widths + quadratic[:, None]*widths**2
    best = cost[np.arange(len(widths)), assignment(cost)].mean()
    joint, shuffle = joint_policies(values, threshold, linear, quadratic)[1:3]
    return best-shuffle, best, shuffle, joint, joint-best


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    rows = list(observations(records, scale, high, policy, thresholds, TEST,
                             evaluate=policies, score_fn=scores))
    report(out, pairs_out, rows, len(TEST), METRICS, 177)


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
