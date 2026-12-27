"""Paired normalized output loss changes on positive unclipped rows."""
import csv
import sys
from functools import partial

import numpy as np

from output_mixture import BOOST, bounded_change
from positive_mass import BLOCK, read_high, read_policy, read_thresholds, row_inputs, run, simulate

TEST = range(317200, 325392)
TERMS = ('total', 'linear', 'quadratic')


def row_effects(record, scale, high, policy, thresholds):
    step = 1-(policy[1]+policy[2][1])/2
    dest, keep, group, _, mass, weight = row_inputs(record, scale, high, policy, thresholds)
    _, _, w, u, d, a, b, _, _ = record[1]
    _, _, left = bounded_change(BOOST*scale, u, d)
    raw, upper, right = bounded_change(high, u, d)
    shift = step*(left-right)
    free = w*(raw == upper)
    linear = (2*free*(a*upper-b)*shift).sum(-1)
    quadratic = (free*a*shift**2).sum(-1)
    # Normalize each redraw before forming a seed mean.
    valid = mass > 0
    values = [np.divide(term, weight, out=np.zeros_like(term), where=valid)
              for term in (linear, quadratic)]
    return dest, keep, group, valid, values


def collect(records, scale, high, policy, thresholds, *, transform=None):
    data = np.zeros((sum(n for n, _ in records), 2, 3))
    start = 0
    for n, record in records:
        if record is not None:
            dest, keep, group, valid, values = row_effects(record, scale, high, policy, thresholds)
            if transform is not None:
                values = transform(*values)
            pairs = np.column_stack([term.sum(0) for term in (*values, valid)])
            np.add.at(data[start:start+n], (dest[keep, 0], group[keep]), pairs[keep])
        start += n
    return data


def report(out, pairs_out, data, seeds, *, terms=TERMS):
    common = (data[:, :, 2] > 0).all(1)
    if common.sum() < 2:
        raise ValueError('need at least two common seeds')
    counts = data[common, :, 2]
    parts = data[common, :, :2]/counts[..., None]
    means = np.concatenate([parts.sum(-1, keepdims=True), parts], axis=-1)
    gaps = means[:, 0]-means[:, 1]
    writer = csv.writer(pairs_out, lineterminator='\n')
    writer.writerow(['seed', 'strong_rows', 'weak_rows', 'strong_'+terms[0], 'weak_'+terms[0],
                     *(name+'_gap' for name in terms)])
    for seed, count, pair, gap in zip(np.asarray(seeds)[common], counts, means, gaps, strict=True):
        writer.writerow([seed, *count.astype(int), *pair[:, 0], *gap])
    rng = np.random.default_rng(165)
    draws = np.empty((20000, 3))
    for i in range(0, len(draws), 200):
        draws[i:i+200] = gaps[rng.integers(len(gaps), size=(200, len(gaps)))].mean(1)
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['term', 'seeds', 'common', 'strong_rows', 'weak_rows', 'strong', 'weak',
                     'gap', 'lower', 'upper'])
    for j, name in enumerate(terms):
        writer.writerow([name, len(data), len(gaps), *counts.sum(0).astype(int),
                         *means[:, :, j].mean(0), gaps[:, j].mean(), lo[j], hi[j]])


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    report(out, pairs_out, collect(records, scale, high, policy, thresholds), TEST)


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
