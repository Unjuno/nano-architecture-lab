"""Out-of-sample replication of the centered read effect and paired interaction."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from centered_read import (COUNT, FIELDS, PATTERNS, RHOS, SEEDS, aggregate, calibrate,
                           check_levels, coefficient, collect, dataset, intervals,
                           predictions, read_scales, read_tables)

TEST = range(61400, 62424)

METRICS = ('active', 'changed_mean', 'vs_mean', 'vs_swap', 'vs_raw', 'vs_power',
           'vs_full', 'vs_none', 'switch_cost', 'estimated_vs_mean')


def switch_cost(beta, base, forward, avg_base, avg_forward, mean):
    """Expected cost of switching with the same frequency on an independent draw."""
    _, centered = predictions(beta, base, forward, avg_base, avg_forward, mean)
    return (abs(mean)*((centered < 0) != (mean < 0))).mean(0)


def summarize(n, record, beta):
    y = aggregate(n, record, beta)
    cost = np.zeros(y.shape[:-1])
    if record is not None:
        dest, terms = record
        np.add.at(cost, tuple(dest.T), switch_cost(beta, *terms[:5])/COUNT)
    swap = y[..., FIELDS.index('vs_swap')]
    selected = y[..., [FIELDS.index(k) for k in METRICS[:-2]]]
    return np.concatenate([selected, cost[..., None], (swap+cost)[..., None]], axis=-1).mean((1, 3))


def contrasts(data):
    delta = data[:, PATTERNS.index('pulse')]-data[:, PATTERNS.index('step')]
    return np.concatenate([data, delta[:, None]], axis=1)


def report(out, records, beta):
    data = contrasts(np.concatenate([summarize(n, r, beta) for n, r in records]))
    write_report(out, data, METRICS)


def write_report(out, data, metrics):
    values = data.reshape(len(data), -1)
    bounds = intervals(values)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['pattern', 'metric', 'mean', 'se', 'lower', 'upper', 'loo_min',
                     'loo_max', 'negative_seeds', 'positive_seeds'])
    labels = [(p, m) for p in (*PATTERNS, 'pulse_minus_step') for m in metrics]
    for label, v, (lo, hi, a, b, neg, pos) in zip(labels, values.T, bounds, strict=True):
        writer.writerow([*label, v.mean(), v.std(ddof=1)/np.sqrt(len(v)), lo, hi, a, b,
                         int(neg), int(pos)])


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    with open(sys.argv[2]) as stream:
        beta = coefficient(stream)
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        report(sys.stdout, dataset(pool, scales, levels, training, TEST), beta)
