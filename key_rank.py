"""Rank fixed gate-derived reductions by signed change in adjacent-key alignment."""
import sys
from functools import partial

import numpy as np

from prefix_rank import (BLOCK, observations, policies, read_high, read_policy,
                         read_thresholds, report, run, simulate)

TEST = range(401200, 409392)
METRICS = ('key_minus_shuffle', 'key', 'shuffle', 'full', 'key_minus_full',
           'linear_gap', 'quadratic_gap', 'rank_changed')


def scores(record, j):
    gates, change = record[1][-2:]
    return np.stack((gates[0, j], change[j]))


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    rows = list(observations(records, scale, high, policy, thresholds, TEST,
                             evaluate=policies, score_fn=scores))
    report(out, pairs_out, rows, len(TEST), METRICS, 175)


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
