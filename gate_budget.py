"""Strong-gate routing versus a uniform subset of identical size per seed."""
import csv
import sys
from functools import partial

import numpy as np

from paired_output_loss import (BLOCK, collect, read_high, read_policy, read_thresholds,
                                run, simulate)

TEST = range(342400, 350592)
METRICS = ('gate_minus_random', 'gate', 'random', 'linear_gap', 'quadratic_gap')


def policies(data):
    counts = data[:, :, 2]
    if np.any(counts <= 0):
        raise ValueError('need both groups in every selected seed')
    total = counts.sum(1, keepdims=True)
    fraction = counts[:, :1]/total
    # Untreated rows have zero change. Each row has inclusion probability k/n.
    gate = data[:, 0, :2]/total
    random = fraction*data[:, :, :2].sum(1)/total
    gap = gate-random
    return np.column_stack([gap.sum(1), gate.sum(1), random.sum(1), gap])


def report(out, pairs_out, data, seeds, *, evaluate=policies, metrics=METRICS):
    common = (data[:, :, 2] > 0).all(1)
    if common.sum() < 2:
        raise ValueError('need at least two common seeds')
    selected = data[common]
    values = evaluate(selected)
    writer = csv.writer(pairs_out, lineterminator='\n')
    writer.writerow(['seed', 'selected_rows', 'other_rows', *metrics])
    for seed, counts, row in zip(np.asarray(seeds)[common], selected[:, :, 2], values, strict=True):
        writer.writerow([seed, *counts.astype(int), *row])
    rng = np.random.default_rng(168)
    draws = np.empty((20000, len(metrics)))
    for i in range(0, len(draws), 200):
        ids = rng.integers(len(values), size=(200, len(values)))
        draws[i:i+200] = values[ids].mean(1)
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['metric', 'seeds', 'common', 'selected_rows', 'other_rows',
                     'mean', 'lower', 'upper'])
    for j, name in enumerate(metrics):
        writer.writerow([name, len(data), len(values), *selected[:, :, 2].sum(0).astype(int),
                         values[:, j].mean(), lo[j], hi[j]])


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
