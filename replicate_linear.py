"""Frozen replication of state projection, with joint checks on both ablations."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from linear_read import (CONTROLS, METRICS, PATTERNS, RHOS, SEEDS, aggregate, calibrate,
                         check_levels, coefficient, collect, contrasts, dataset, read_scales,
                         read_tables, write_report)

TEST = range(68000, 69024)


def joint_intervals(values, draws=20000):
    """Two-sided max absolute standardized deviation across paired contrasts."""
    n = len(values)
    if n < 2 or not np.isfinite(values).all():
        raise ValueError('expected finite contrasts on at least two seeds')
    center = values.mean(0)
    se = values.std(0, ddof=1)/np.sqrt(n)
    if np.any(se <= 0):
        raise ValueError('constant contrast cannot be standardized')
    rng = np.random.default_rng(70506)
    counts = rng.multinomial(n, np.full(n, 1/n), size=draws)
    z = (counts @ (values-center)/n)/se
    critical = np.quantile(np.max(abs(z), axis=1), .95)
    return center, se, critical


def interaction(data):
    """Both - power only - signal only + neither, before resampling."""
    def vs(name):
        return data[..., METRICS.index('vs_'+name)]
    return vs('power')+vs('signal')-vs('mean')


def report(out, joint, records, beta):
    data = np.concatenate([aggregate(n, r, beta) for n, r in records])
    columns = [METRICS.index('vs_'+name) for name in CONTROLS]
    values = data[..., columns].reshape(len(data), -1)
    means, errors, critical = joint_intervals(values)
    writer = csv.writer(joint, lineterminator='\n')
    writer.writerow(['pattern', 'control', 'mean', 'se', 'critical', 'lower', 'upper'])
    labels = [(p, c) for p in PATTERNS for c in CONTROLS]
    for label, m, se in zip(labels, means, errors, strict=True):
        writer.writerow([*label, m, se, critical, m-critical*se, m+critical*se])
    expanded = np.concatenate([data, interaction(data)[..., None]], axis=-1)
    write_report(out, contrasts(expanded), (*METRICS, 'interaction'))


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    with open(sys.argv[2]) as stream:
        beta = coefficient(stream)
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        records = dataset(pool, scales, levels, training, TEST)
    with open(sys.argv[3], 'w') as joint:
        report(sys.stdout, joint, records, beta)
