"""Test mean improvement and separate its frequency from its conditional size."""
import csv
import sys
from functools import partial

import numpy as np

from absolute_output_loss import (BLOCK, collect, magnitudes, read_high, read_policy,
                                  read_thresholds, run, simulate)

TEST = range(334000, 342192)
TERMS = ('improvement', 'frequency', 'conditional_size')


def improvement(linear, quadratic):
    _, gain = magnitudes(linear, quadratic)
    return gain, gain > 0


def estimates(means):
    # Select a common seed uniformly, then a row uniformly within each gate group.
    gain, frequency = np.moveaxis(means, -1, 0)
    size = np.divide(gain, frequency, out=np.full_like(gain, np.nan), where=frequency > 0)
    return np.stack([gain, frequency, size], axis=-1)


def report(out, pairs_out, data, seeds):
    common = (data[:, :, 2] > 0).all(1)
    if common.sum() < 2:
        raise ValueError('need at least two common seeds')
    selected = data[common]
    per_seed = selected[..., :2]/selected[..., 2:]
    values = estimates(per_seed.mean(0))
    writer = csv.writer(pairs_out, lineterminator='\n')
    writer.writerow(['seed', 'strong_rows', 'weak_rows', 'strong_improved', 'weak_improved',
                     'strong_gain', 'weak_gain'])
    for seed, row, means in zip(np.asarray(seeds)[common], selected, per_seed, strict=True):
        writer.writerow([seed, *row[:, 2].astype(int), *row[:, 1].astype(int), *means[:, 0]])
    rng = np.random.default_rng(167)
    draws = np.empty((20000, len(TERMS)))
    for i in range(0, len(draws), 200):
        ids = rng.integers(len(selected), size=(200, len(selected)))
        sample = estimates(per_seed[ids].mean(1))
        draws[i:i+200] = sample[:, 0]-sample[:, 1]
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['term', 'seeds', 'common', 'strong', 'weak', 'gap', 'lower', 'upper',
                     'valid_draws'])
    for j, name in enumerate(TERMS):
        valid = draws[np.isfinite(draws[:, j]), j]
        ci = np.quantile(valid, [.025, .975]) if len(valid) else ['', '']
        strong, weak = values[:, j]
        writer.writerow([name, len(data), len(selected), strong, weak, strong-weak,
                         *ci, len(valid)])


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    data = collect(records, scale, high, policy, thresholds, transform=improvement)
    report(out, pairs_out, data, TEST)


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
