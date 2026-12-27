"""Equal-seed probability of superiority over all within-seed row pairs."""
import csv
import sys
from functools import partial

import numpy as np

from positive_mass import BLOCK, read_high, read_policy, read_thresholds, row_inputs, run, simulate

TEST = range(300400, 308592)


def grouped_rows(records, scale, high, policy, thresholds):
    groups = [([], []) for _ in range(sum(n for n, _ in records))]
    start = 0
    for n, record in records:
        if record is not None:
            dest, keep, group, _, mass, weight = row_inputs(record, scale, high, policy, thresholds)
            for i, j in zip(*np.nonzero((mass > 0) & keep)):
                groups[start+dest[j, 0]][group[j]].append(mass[i, j]/weight[j])
        start += n
    return groups


def comparisons(groups, seeds):
    for seed, (strong, weak) in zip(seeds, groups, strict=True):
        if not len(strong) or not len(weak):
            continue
        diff = np.subtract.outer(strong, weak)
        if not np.isfinite(diff).all():
            raise ValueError('invalid row difference')
        wins = np.count_nonzero(diff > 0)
        ties = np.count_nonzero(diff == 0)
        yield seed, len(strong), len(weak), wins, diff.size-wins-ties, ties, (wins+.5*ties)/diff.size


def report(out, pairs_out, groups, seeds):
    records = list(comparisons(groups, seeds))
    if len(records) < 2:
        raise ValueError('need at least two common seeds')
    writer = csv.writer(pairs_out, lineterminator='\n')
    writer.writerow(['seed', 'strong_rows', 'weak_rows', 'wins', 'losses', 'ties', 'rate'])
    writer.writerows(records)
    rates = np.array([r[-1] for r in records])
    rng = np.random.default_rng(163)
    draws = np.empty(20000)
    for i in range(0, len(draws), 200):
        draws[i:i+200] = rng.choice(rates, (200, len(rates))).mean(1)
    lo, hi = np.quantile(draws, [.025, .975])
    wins, losses, ties = np.array([r[3:6] for r in records]).sum(0)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['seeds', 'common', 'wins', 'losses', 'ties', 'mean', 'lower', 'upper',
                     'pooled_rate'])
    writer.writerow([len(groups), len(records), wins, losses, ties, rates.mean(), lo, hi,
                     (wins+.5*ties)/(wins+losses+ties)])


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
