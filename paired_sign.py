"""One-sided exact test of positive within-seed coefficient differences."""
import csv
import sys
from functools import partial
from math import comb

import numpy as np

from common_replication import (BLOCK, read_high, read_policy, read_thresholds,
                                row_terms, run, simulate, write_pairs)
from common_seeds import bootstrap, paired

TEST = range(292000, 300192)


def sign_test(gaps):
    gaps = np.asarray(gaps)
    if gaps.ndim != 1 or not np.isfinite(gaps).all():
        raise ValueError('expected finite paired differences')
    wins = int(np.count_nonzero(gaps > 0))
    losses = int(np.count_nonzero(gaps < 0))
    n = wins+losses
    if not n:
        raise ValueError('no nonzero paired differences')
    # Inclusive upper tail under p=1/2. Exclude exact ties only.
    tail = sum(comb(n, k) for k in range(wins, n+1))
    return wins, losses, len(gaps)-n, wins/n, tail/(1 << n)


def summarize(out, rows):
    common = paired(rows)
    gaps = common[:, 0, 0]-common[:, 1, 0]
    result = sign_test(gaps)
    # The secondary mean retains all common seeds, including ties.
    lo, hi = bootstrap(common[..., :2])[:, 2]
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['seeds', 'common', 'positive', 'negative', 'ties', 'positive_fraction',
                     'p_greater', 'mean_gap', 'lower', 'upper'])
    writer.writerow([len(rows), len(gaps), *result, gaps.mean(), lo, hi])


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    rows = row_terms(records, scale, high, policy, thresholds, with_ratio=True)
    summarize(out, rows)
    write_pairs(pairs_out, rows, TEST)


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
