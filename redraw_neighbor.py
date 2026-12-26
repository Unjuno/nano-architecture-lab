"""Measure conditional variation of the neighbor slope with repeated value draws."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from fit_neighbor import (TRAIN, SEEDS, RHOS, AGES, PATTERNS, FIELDS, aggregate,
                          batches, calibrate, check_levels, collect, intervals, losses,
                          read_scales, read_tables, sample, simulate)

TEST = range(60000, 60512)
STREAMS = (46, 82, *range(8600, 8630))
BLOCK = 4


def repeated(seeds, scales, levels, training):
    record = sample(seeds, scales, levels, training, simulate, STREAMS)
    if record is None:
        return np.zeros((len(STREAMS), 0, 2))
    _, (base, forward, _, linear, q, _) = record
    weak, strong = losses(linear, q)
    return np.stack([forward-base, strong-weak-base], axis=-1)


def draw_data(pool, scales, levels, training):
    chunks = [TRAIN[i:i+3] for i in range(0, len(TRAIN), 3)]
    return np.concatenate(pool.starmap(repeated, [(s, scales, levels, training)
                                                  for s in chunks]), axis=1)


def slope(data):
    """Remove a separate intercept for each path, proposal and evaluation time."""
    if len(data) < 2:
        raise ValueError('need at least two draws per path')
    x, y = (data-data.mean(axis=0)).transpose(2, 0, 1)
    denom = (x*x).sum()
    if not denom:
        raise ValueError('no within-path variation')
    return (x*y).sum()/denom


def summarize(out, data):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample', 'draws', 'beta', 'sd_across_blocks'])
    blocks = np.split(data, len(STREAMS)//BLOCK)
    for count in (2, BLOCK):
        estimates = [slope(block[:count]) for block in blocks]
        for i, beta in enumerate(estimates):
            writer.writerow([i, count, beta, ''])
        writer.writerow(['mean', count, np.mean(estimates), np.std(estimates, ddof=1)])
    pooled = slope(data)
    writer.writerow(['pooled', len(data), pooled, ''])
    return pooled, slope(data[:2])


def report(out, records, pooled, pair):
    def evaluate(beta):
        return np.concatenate([aggregate(n, r, beta) for n, r in records]).mean((1, 3))
    y, baseline = evaluate(pooled), evaluate(pair)
    direct = ['vs_none', 'mse_vs_power']
    diff = (y-baseline)[..., [FIELDS.index(k) for k in direct]]
    y = np.concatenate([y, diff], axis=-1)
    names = (*FIELDS, 'vs_pair', 'mse_vs_pair')
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['pattern', 'metric', 'mean', 'se', 'lower', 'upper'])
    for p, pattern in enumerate(PATTERNS):
        values = y[:, p]
        bounds = intervals(values)[:, :2]
        for name, v, ci in zip(names, values.T, bounds, strict=True):
            writer.writerow([pattern, name, v.mean(), v.std(ddof=1)/np.sqrt(len(v)), *ci])


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        data = draw_data(pool, scales, levels, training)
        with open(sys.argv[2], 'w') as out:
            pooled, pair = summarize(out, data)
        report(sys.stdout, batches(pool, TEST, scales, levels, training), pooled, pair)
