"""Per-row effect of lowering H in strong and weak gates on declining pulses."""
import csv
import sys
from functools import partial

import numpy as np

from gate_shrink import PATTERNS
from key_direction import (BLOCK, RHOS, effects, read_high, read_policy, read_thresholds,
                           run, simulate)

TEST = range(227900, 231996)
METRICS = ('strong', 'weak', 'strong_minus_weak')


def totals(records, scale, high, policy, thresholds, *, with_curve=False):
    # Last axis holds the loss change and the number of eligible redraws, optionally followed by the quadratic term.
    data = np.zeros((sum(n for n, _ in records), 2, 3 if with_curve else 2))
    start = 0
    for n, record in records:
        if record is not None:
            dest, terms = record
            *inputs, change = terms
            mask = (dest[:, 1] == RHOS.index(.98)) & (dest[:, 2] == PATTERNS.index('pulse'))
            if not np.all(change[mask] < 0):
                raise ValueError('expected falling key similarity')
            steep, strong, _, up, down, curve = effects(dest, inputs, scale, high, policy,
                                                       thresholds)
            _, shared, ratios = policy
            factor = 2*(1-ratios[1])/(ratios[1]-shared)
            ceiling = factor*up+factor*(factor-1)*curve*steep
            pairs = np.column_stack([(down-ceiling).sum(0), steep.sum(0)])
            if with_curve:
                # curve corresponds to one step. From H=1 to down spans factor+1 steps.
                quadratic = (factor+1)**2*curve*steep
                pairs = np.column_stack([pairs, quadratic.sum(0)])
            np.add.at(data[start:start+n], (dest[mask, 0], (~strong[mask]).astype(int)),
                      pairs[mask])
        start += n
    return data


def estimates(sums):
    if np.any(sums[..., 1] <= 0):
        raise ValueError('empty gate group')
    strong, weak = np.moveaxis(sums[..., 0]/sums[..., 1], -1, 0)
    return np.stack([strong, weak, strong-weak], axis=-1)


def bootstrap(data, draws=20000):
    rng = np.random.default_rng(149)
    samples = np.empty((draws, 3))
    for i in range(0, draws, 128):
        block = samples[i:i+128]
        ids = rng.integers(len(data), size=(len(block), len(data)))
        block[:] = estimates(data[ids].sum(1))
    return np.quantile(samples, [.025, .975], axis=0)


def experiment(out, records, scale, *, high, policy, thresholds):
    data = totals(records, scale, high, policy, thresholds)
    if len(data) != len(TEST):
        raise ValueError('incomplete evaluation sample')
    report_rows(csv.writer(out, lineterminator='\n'), data)


def report_rows(writer, data, *, prefix='', header=True):
    sums = data.sum(0)
    values = estimates(sums)
    lo, hi = bootstrap(data)
    if header:
        writer.writerow(['metric', 'rows', 'seeds_with_rows', 'mean', 'lower', 'upper',
                     'quarter_1', 'quarter_2', 'quarter_3', 'quarter_4'])
    quarters = estimates(data.reshape(4, -1, 2, 2).sum(1))
    for j, name in enumerate(METRICS):
        counts = [int(sums[j, 1]), np.count_nonzero(data[:, j, 1])] if j < 2 else ['', '']
        writer.writerow([prefix+name, *counts, values[j], lo[j], hi[j], *quarters[:, j]])


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    report = partial(experiment, high=high, policy=policy, thresholds=thresholds)
    run(TEST, report, batch_size=BLOCK, evaluator=simulate)
