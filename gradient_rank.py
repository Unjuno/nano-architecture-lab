"""Give larger reductions to redraws with less negative predicted slopes."""
import sys
from functools import partial

import numpy as np

from distance_rank import (BLOCK, observations, policies, read_high, read_policy,
                           read_thresholds, report, run, simulate)

TEST = range(434800, 442992)
METRICS = ('gradient_minus_shuffle', 'gradient', 'shuffle', 'optimal',
           'gradient_minus_optimal', 'linear_gap', 'quadratic_gap')


def scores(record, indices, *, scale):
    pred, curvature = record[1][:2]
    gate = record[1][-2][0, indices[1]]
    # reverse_moments gives the smallest score the largest reduction.
    slope = pred[indices]+2*scale*curvature[indices]
    return np.stack((gate, -slope))


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    rows = list(observations(records, scale, high, policy, thresholds, TEST,
                             evaluate=policies, score_fn=partial(scores, scale=scale), include_draw=True))
    report(out, pairs_out, rows, len(TEST), METRICS, 179)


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
