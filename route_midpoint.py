"""Mix outputs on matched-history readout disagreement, using frozen direction cuts."""
import csv
import sys
from functools import partial
from multiprocessing import Pool

import numpy as np

import layout_midpoint as mix
from route_threshold import (AGES, COUNT, PATTERNS, RHOS, SEEDS, boundary, calibrate,
                             check_levels, coefficient, collect, contrasts, dataset, paths,
                             read_levels, read_scales, read_tables, simulate, write_report)

TEST = range(87800, 88824)
METRICS = tuple({'vs_early': 'vs_base', 'vs_recent': 'vs_matched'}.get(k, k)
                for k in mix.METRICS) + ('vs_direction', 'direction_vs_base',
                                         'up_vs_base', 'down_vs_base', 'up_split', 'down_split')


def read_cuts(stream):
    rows = [r for r in csv.DictReader(stream) if r['sample'] == 'all']
    result = []
    for name in ('up', 'down'):
        value, = [float(r['threshold']) for r in rows if r['direction'] == name]
        if not (value == -1 or 0 <= value <= 1):
            raise ValueError('invalid direction threshold')
        result.append(value)
    return tuple(result)


def compare(scores, linear, q, cuts):
    a, b = paths(scores)
    shared = mix.compare((a, b), linear, q)
    x, y = (np.where(score < 0, mix.STRONG, mix.WEAK) for score in (a, b))
    chosen = (x+y)/2
    threshold = np.where(b < 0, *cuts)
    routed = np.where(boundary(a, b) <= threshold, y, x)

    def diff(t, ref):
        return (t-ref)*(linear+(t+ref)*q)

    delta = diff(chosen, x)
    extra = np.stack([diff(chosen, routed), diff(routed, x), delta*(x < y),
                      delta*(x > y), x < y, x > y], axis=-1).mean(0)
    return np.concatenate([shared, extra], axis=-1)


def aggregate(n, record, cuts):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        np.add.at(result, (dest[:, 0], dest[:, 2]), compare(*terms, cuts))
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records, cuts):
    data = np.concatenate([aggregate(n, r, cuts) for n, r in records])
    write_report(out, contrasts(data), METRICS)


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    with open(sys.argv[2]) as stream:
        codebook = read_levels(stream)
    with open(sys.argv[3]) as stream:
        beta = coefficient(stream)
    with open(sys.argv[4]) as stream:
        cuts = read_cuts(stream)
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        records = dataset(pool, scales, levels, training, (codebook, beta), TEST,
                          partial(simulate, with_loss=True))
        report(sys.stdout, records, cuts)
