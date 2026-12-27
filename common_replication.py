"""Fixed-size independent replication of the within-seed gate comparison."""
import csv
import sys
from functools import partial

import numpy as np

from common_seeds import (BLOCK, read_high, read_policy, read_thresholds, report,
                          row_terms, run, simulate)

TEST = range(283600, 291792)


def write_pairs(out, rows, seeds):
    """Export the paired observations used by the bootstrap in input seed order."""
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['seed', 'strong_rows', 'weak_rows', 'strong', 'weak', 'paired_gap'])
    for seed, groups in zip(seeds, rows, strict=True):
        counts = groups[:, 1]
        if np.all(counts > 0):
            strong, weak = groups[:, 4]/counts
            writer.writerow([seed, *counts.astype(int), strong, weak, strong-weak])


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    rows = row_terms(records, scale, high, policy, thresholds, with_ratio=True)
    report(out, rows)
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
