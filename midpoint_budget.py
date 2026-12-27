"""Test the midpoint allocation against both fixed-budget endpoints."""
import csv
import sys
from functools import partial

import numpy as np

from uniform_budget import (BLOCK, collect, policies as endpoints, read_high, read_policy,
                            read_thresholds, run, simulate)

TEST = range(359200, 367392)
METRICS = ('mid_minus_gate', 'mid_minus_uniform', 'mid', 'gate', 'uniform', 'saving')


def policies(data):
    gate, uniform = endpoints(data)[:, 1:3].T
    counts = data[:, :, 2]
    total = counts.sum(1)
    p = counts[:, :1]/total[:, None]
    concentrated = np.array([1., 0.])
    fraction = (concentrated+p)/2
    linear, quadratic = data[:, :, 0], data[:, :, 1]
    mid = (fraction*(linear+fraction*quadratic)).sum(1)/total
    saving = (quadratic*(concentrated-p)**2).sum(1)/(4*total)
    np.testing.assert_allclose(mid+saving, (gate+uniform)/2, atol=1e-18, rtol=1e-10)
    return np.column_stack([mid-gate, mid-uniform, mid, gate, uniform, saving])


def joint_interval(gaps, draws=20000):
    # Both contrasts have the same units. Resample them together.
    center = gaps.mean(0)
    rng = np.random.default_rng(170)
    maxima = np.empty(draws)
    for i in range(0, draws, 200):
        block = maxima[i:i+200]
        ids = rng.integers(len(gaps), size=(len(block), len(gaps)))
        block[:] = abs(gaps[ids].mean(1)-center).max(1)
    radius = np.quantile(maxima, .95)
    return center-radius, center+radius


def report(out, pairs_out, data, seeds):
    common = (data[:, :, 2] > 0).all(1)
    if common.sum() < 2:
        raise ValueError('need at least two common seeds')
    counts = data[common, :, 2].astype(int)
    values = policies(data[common])
    writer = csv.writer(pairs_out, lineterminator='\n')
    writer.writerow(['seed', 'strong_rows', 'weak_rows', *METRICS])
    for seed, count, row in zip(np.asarray(seeds)[common], counts, values, strict=True):
        writer.writerow([seed, *count, *row])
    lo, hi = joint_interval(values[:, :2])
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['metric', 'seeds', 'common', 'strong_rows', 'weak_rows',
                     'mean', 'joint_lower', 'joint_upper'])
    for j, name in enumerate(METRICS):
        ci = [lo[j], hi[j]] if j < 2 else ['', '']
        writer.writerow([name, len(data), len(values), *counts.sum(0), values[:, j].mean(), *ci])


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
