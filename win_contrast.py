"""Contrast wins of group means with row-pair win rates on identical seeds."""
import csv
import sys
from functools import partial

import numpy as np

from row_wins import (BLOCK, comparisons, grouped_rows, read_high, read_policy,
                      read_thresholds, run, simulate)

TEST = range(308800, 316992)
METRICS = ('mean_win', 'row_rate', 'mean_minus_row')


def report(out, pairs_out, groups, seeds):
    observations = []
    ties = 0
    writer = csv.writer(pairs_out, lineterminator='\n')
    writer.writerow(['seed', 'strong_rows', 'weak_rows', 'row_ties', 'strong_mean',
                     'weak_mean', *METRICS])
    for record in comparisons(groups, range(len(groups))):
        i, ns, nw, _, _, row_ties, rate = record
        strong, weak = map(np.mean, groups[i])
        if strong == weak:
            ties += 1
            continue
        win = int(strong > weak)
        observations.append((win, rate, win-rate))
        writer.writerow([seeds[i], ns, nw, row_ties, strong, weak, *observations[-1]])
    if len(observations) < 2:
        raise ValueError('need at least two common seeds with unequal means')
    data = np.asarray(observations)
    rng = np.random.default_rng(164)
    draws = np.empty((20000, len(METRICS)))
    for i in range(0, len(draws), 200):
        ids = rng.integers(len(data), size=(200, len(data)))
        draws[i:i+200] = data[ids].mean(1)
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['metric', 'seeds', 'common', 'mean_ties', 'used', 'mean', 'lower', 'upper'])
    for j, name in enumerate(METRICS):
        writer.writerow([name, len(groups), len(data)+ties, ties, len(data),
                         data[:, j].mean(), lo[j], hi[j]])


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    report(out, pairs_out, grouped_rows(records, scale, high, policy, thresholds), TEST)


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
