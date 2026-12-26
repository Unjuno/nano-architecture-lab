"""Weight early and recent amplitude layouts using independent disagreement residuals."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from layout_midpoint import (AGES, COUNT, PATTERNS, RHOS, SEEDS, STRONG, WEAK, calibrate,
                             check_levels, collect, contrasts, dataset, read_levels,
                             read_scales, read_tables, simulate, write_report)

TRAIN = range(81200, 81712)
TEST = range(81800, 82824)


def gap(linear, q):
    return (STRONG-WEAK)*(linear+(STRONG+WEAK)*q)


def statistics(n, record):
    result = np.zeros((n, 6))
    if record is not None:
        dest, (pred, linear, q) = record
        early, recent = pred
        split = (early < 0) != (recent < 0)
        e, r = pred-gap(linear, q)
        x = recent-early
        moments = np.stack([split, e*e, r*r, e*r, -x*e, x*x], axis=-1)
        np.add.at(result, dest[:, 0], (moments*split[..., None]).sum(0))
    return result


def weights(stats):
    count, ee, rr, er, cross, square = stats.sum(0)
    if count <= 0 or square <= 0 or ee+rr <= 0:
        raise ValueError('no informative disagreements')
    raw = cross/square
    return np.clip(raw, 0., 1.), ee/(ee+rr)


def train(out, records):
    stats = np.concatenate([statistics(n, record) for n, record in records])
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample', 'seeds', 'split_seeds', 'disagreements', 'early_mse',
                     'recent_mse', 'error_product', 'unconstrained', 'recent_weight',
                     'inverse_mse_weight', 'loo_min', 'loo_max', 'loo_zero', 'loo_one',
                     'residual_cosine', 'score_gap_mse'])
    blocks = [('all', stats), *[(f'quarter_{i+1}', block)
                                 for i, block in enumerate(np.array_split(stats, 4))]]
    for name, block in blocks:
        total = block.sum(0)
        count, ee, rr, er, cross, square = total
        deleted = total-block
        if np.any(deleted[:, 5] <= 0):
            raise ValueError('need multiple informative seeds for deletion diagnostic')
        loo = np.clip(deleted[:, 4]/deleted[:, 5], 0., 1.)
        writer.writerow([name, len(block), np.count_nonzero(block[:, 0]), int(count),
                         ee/count, rr/count, er/count, cross/square, *weights(block),
                         loo.min(), loo.max(), (loo==0).sum(), (loo==1).sum(),
                         er/np.sqrt(ee*rr) if ee*rr > 0 else '', square/count])
    return weights(stats)


CONTROLS = ('early', 'recent', 'average', 'inverse')
METRICS = ('active', 'disagree', 'wrong', *('changed_'+k for k in CONTROLS),
           *('vs_'+k for k in CONTROLS), *('wrong_vs_'+k for k in CONTROLS),
           *('mse_vs_'+k for k in CONTROLS), 'inverse_changed_average',
           'inverse_vs_average', 'vs_midpoint')


def blend(pred, w):
    if not 0 <= w <= 1:
        raise ValueError('weight outside unit interval')
    return (1-w)*pred[0]+w*pred[1]


def compare(pred, linear, q, learned, inverse):
    early, recent = pred
    split = (early < 0) != (recent < 0)
    score = blend(pred, learned)
    flag = score < 0
    target = gap(linear, q)
    avg = (early+recent)/2
    naive = blend(pred, inverse)
    controls = (early, recent, avg, naive)
    def loss(a, b):
        return ((a < 0).astype(float)-(b < 0))*target
    def wrong(a):
        return (((a < 0) != (target < 0)) & (target != 0) & split).astype(float)
    def mse(b):
        return split*((score-target)**2-(b-target)**2)
    midpoint = split*(np.where(flag, .5, -.5)*target+q*((STRONG-WEAK)/2)**2)
    return np.stack([np.ones_like(score), split, wrong(score),
                     *(flag != (b < 0) for b in controls), *(loss(score, b) for b in controls),
                     *(wrong(score)-wrong(b) for b in controls), *(mse(b) for b in controls),
                     (naive < 0) != (avg < 0), loss(naive, avg), midpoint], axis=-1).mean(0)


def aggregate(n, record, learned, inverse):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        np.add.at(result, (dest[:, 0], dest[:, 2]), compare(*terms, learned, inverse))
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records, learned, inverse):
    data = np.concatenate([aggregate(n, r, learned, inverse) for n, r in records])
    write_report(out, contrasts(data), METRICS)


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    with open(sys.argv[2]) as stream:
        codebook = read_levels(stream)
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        def collect_layouts(seeds):
            return dataset(pool, scales, levels, training, codebook, seeds, simulate)
        records = collect_layouts(TRAIN)
        with open(sys.argv[3], 'w') as out:
            fitted = train(out, records)
        report(sys.stdout, collect_layouts(TEST), *fitted)
