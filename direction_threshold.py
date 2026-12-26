"""Fit separate routing thresholds for increasing and decreasing output strength."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from route_threshold import (AGES, COUNT, PATTERNS, RHOS, SEEDS, TRAIN, boundary, calibrate,
                             check_levels, coefficient, collect, contrasts, dataset, events,
                             optimum, paths, read_levels, read_scales, read_tables,
                             simulate, write_report)

TEST = range(85400, 86424)

DIRECTIONS = ('up', 'down')
FIELDS = ('split', 'switched', 'common_switched', 'changed_common', 'vs_base',
          'vs_common', 'benefit', 'cost', 'common_vs_base')
METRICS = ('active', 'vs_base', 'vs_common', 'vs_reversed', 'vs_average',
           'common_vs_base', 'up_minus_down', 'common_up_minus_down',
           'adjustment_up_minus_down', *(d+'_'+k for d in DIRECTIONS for k in FIELDS))


def train(out, records):
    n, seed, cuts, delta, _, up = events(records, with_direction=True)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample', 'direction', 'split', 'threshold', 'switched', 'vs_base',
                     'vs_common', 'loo_min', 'loo_max'])
    ids = np.arange(n)
    blocks = [('all', ids), *[(f'quarter_{i+1}', b) for i, b in enumerate(np.array_split(ids, 4))]]
    thresholds = []
    for label, block in blocks:
        active = np.isin(seed, block)
        norm = len(block)*COUNT*len(RHOS)*len(PATTERNS)*len(AGES)*2
        common = optimum(cuts[active], delta[active])
        for name, mask in [('common', active), ('up', active & up), ('down', active & ~up)]:
            s, c, d = seed[mask], cuts[mask], delta[mask]
            threshold = optimum(c, d)
            loo = [optimum(c[s != j], d[s != j]) for j in block]
            chosen = c <= threshold
            loss = d[chosen].sum()
            writer.writerow([label, name, len(s), threshold, chosen.sum(), loss/norm,
                             (loss-d[c <= common].sum())/norm, min(loo), max(loo)])
            if label == 'all':
                thresholds.append(threshold)
    return tuple(thresholds)


def compare(scores, target, common, up, down):
    a, b = paths(scores)
    strong = b < 0
    split = (a < 0) != strong
    cut = boundary(a, b)
    chosen = split & (cut <= np.where(strong, up, down))
    swapped = split & (cut <= np.where(strong, down, up))
    pooled = split & (cut <= common)
    delta = (strong.astype(float)-(a < 0))*target
    loss = chosen*delta
    base_common = pooled*delta
    adjustment = loss-base_common
    avg = ((a+b < 0).astype(float)-(a < 0))*target
    sign = np.where(strong, 1., -1.)
    columns = [np.ones_like(a), loss, adjustment, loss-swapped*delta, loss-avg, base_common,
               loss*sign, base_common*sign, adjustment*sign]
    for direction in (strong, ~strong):
        columns.extend([direction & split, direction & chosen, direction & pooled,
                        direction & (chosen != pooled), direction*loss, direction*adjustment,
                        direction*np.maximum(-loss, 0.), direction*np.maximum(loss, 0.),
                        direction*base_common])
    return np.stack(columns, axis=-1).mean(0)


def aggregate(n, record, thresholds):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        np.add.at(result, (dest[:, 0], dest[:, 2]), compare(*terms, *thresholds))
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records, thresholds):
    data = np.concatenate([aggregate(n, r, thresholds) for n, r in records])
    write_report(out, contrasts(data), METRICS)


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    with open(sys.argv[2]) as stream:
        codebook = read_levels(stream)
    with open(sys.argv[3]) as stream:
        beta = coefficient(stream)
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        def records(seeds):
            return dataset(pool, scales, levels, training, (codebook, beta), seeds, simulate)
        with open(sys.argv[4], 'w') as out:
            thresholds = train(out, records(TRAIN))
        report(sys.stdout, records(TEST), thresholds)
