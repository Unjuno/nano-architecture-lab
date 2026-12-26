"""Probe a fixed correction at strengths from zero to twice the distance change."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from routed_loss import (AGES, COUNT, PATTERNS, RHOS, SEEDS, active_losses, calibrate,
                         collect, intervals, read_scales, read_tables)

TEST = range(54100, 54612)
SCALES = np.arange(9)/4
FIELDS = ('active', 'linear', 'quadratic', 'slope_at_full', 'slope_at_double',
          'full_vs_none', *[f't{int(t*100)}_vs_full' for t in SCALES])


def check_levels(levels):
    # Each of two edge contributions is at most the level range / 8.
    # The turn mask is a subset of the distance mask, so each edge has weight
    # 0, 1 or t. This also covers duplicated edges at the boundaries.
    bound = 2*max(SCALES)*np.ptp(levels)/8
    if not (np.min(levels) >= bound and np.max(levels)+bound <= 2):
        raise ValueError('cannot guarantee unclipped output multipliers')


def curve(half, full):
    """Recover L,Q in loss(t)-loss(0) = t L + t^2 Q from paired evaluations."""
    q = 2*(full-2*half)
    if np.any(q < -1e-15):
        raise ValueError('negative curvature')
    linear = full-q
    contrasts = [(t-1)*(linear+(t+1)*q) for t in SCALES]
    return np.stack([np.ones_like(full), linear, q, linear+2*q, linear+4*q,
                     full, *contrasts], axis=-1)


def aggregate(n, active):
    result = np.zeros((n, 2, len(PATTERNS), len(AGES), len(FIELDS)))
    if active is not None:
        dest, _, half, full = active
        np.add.at(result, tuple(dest.T), curve(half, full))
    return result/COUNT


def optimum(linear, q):
    if q <= 0:
        return 2. if linear < 0 else 0.
    return np.clip(-linear/(2*q), 0., 2.)


def report(out, y):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['before', 'after', 'pattern', 'age', 'in_sample_minimizer',
                     *FIELDS, *[k+'_se' for k in FIELDS],
                     *[k+s for k in FIELDS[3:] for s in ('_lower', '_upper')]])
    both = np.concatenate([y, y.mean(1, keepdims=True)], axis=1)
    grouped = np.concatenate([both, both.mean(3, keepdims=True)], axis=3)
    data = grouped.reshape(len(y), -1, len(FIELDS))
    bounds = intervals(data[..., 3:].reshape(len(y), -1))[:, :2].reshape(data.shape[1], -1)
    stats = np.column_stack([data.mean(0), data.std(0, ddof=1)/np.sqrt(len(y)), bounds])
    labels = [(a, b, p, age) for a, b in (RHOS, RHOS[::-1], ('both', 'both'))
              for p in PATTERNS for age in (*AGES, 'all')]
    for label, row in zip(labels, stats, strict=True):
        best = optimum(row[1], row[2])
        writer.writerow([*label, f'{best:.12g}', *[f'{v:.12g}' for v in row]])


def run(out, scales, levels, training, seeds=TEST):
    check_levels(levels)
    batches = [seeds[i:i+6] for i in range(0, len(seeds), 6)]
    with Pool(4) as pool:
        records = pool.starmap(active_losses, [(s, scales, levels, training) for s in batches])
    report(out, np.concatenate([aggregate(len(s), r) for s, r in zip(batches, records, strict=True)]))


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    run(sys.stdout, scales, levels, training)
