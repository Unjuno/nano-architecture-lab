"""Drop predicted non-improving reductions after assignment without reallocating."""
import sys
from functools import partial

import numpy as np

from predicted_assignment import (BLOCK, assignment, fractions, observations, read_high,
                                  read_policy, read_thresholds, report, run, scores, simulate)

TEST = range(502000, 510192)
METRICS = ('skip_minus_fixed', 'skip', 'fixed', 'positive_rows', 'skipped_rows',
           'skipped_width', 'assigned_width')


def allocate(values, threshold):
    gate, _, p, q = values
    widths, _ = fractions(gate, threshold)
    costs = p[:, None]*widths+q[:, None]*widths**2
    selected = assignment(costs)
    assigned = widths[selected]
    positive = assigned > 0
    skip = positive & (costs[np.arange(len(widths)), selected] >= 0)
    return assigned, skip


def policies(values, threshold, linear, quadratic):
    assigned, skip = allocate(values, threshold)
    positive = assigned > 0
    actual = linear*assigned+quadratic*assigned**2
    fixed = actual.mean()
    reduced = np.where(skip, 0., actual).mean()
    return (reduced-fixed, reduced, fixed, int(positive.sum()), int(skip.sum()),
            assigned[skip].sum(), assigned.sum())


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    step = 1-(policy[1]+policy[2][1])/2
    score_fn = partial(scores, scale=scale, high=high, step=step)
    rows = list(observations(records, scale, high, policy, thresholds, TEST,
                             evaluate=policies, score_fn=score_fn, include_draw=True))
    report(out, pairs_out, rows, len(TEST), METRICS, 187)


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
