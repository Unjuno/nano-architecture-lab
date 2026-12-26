"""Optimize a switch threshold on matched-history readouts and measure net capture."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from route_headroom import (AGES, COUNT, PATTERNS, RHOS, ROUTES, SEEDS, TEST as TRAIN,
                            calibrate, check_levels, coefficient, collect, contrasts,
                            dataset, read_levels, read_scales, read_tables, simulate,
                            write_report)

TEST = range(84200, 85224)

METRICS = ('active', 'split', 'switched', 'changed_average', 'vs_base', 'vs_average',
           'vs_matched', 'benefit', 'cost', 'ceiling', 'average_vs_base')


def paths(scores):
    return scores[0], scores[1+ROUTES.index('matched')]


def boundary(a, b):
    denom = abs(a)+abs(b)
    return np.divide(abs(a), denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)


def optimum(cuts, changes):
    """Choose a prefix of sorted boundary groups, breaking cost ties toward fewer switches."""
    if not len(cuts):
        return -1.
    if np.any(np.diff(cuts) < 0):
        raise ValueError('expected sorted boundaries')
    unique, idx = np.unique(cuts, return_index=True)
    curve = np.r_[0., np.cumsum(np.add.reduceat(changes.astype(np.longdouble), idx))]
    i = np.argmin(curve)
    if i == 0:
        return -1.
    if i == len(unique):
        return 1.
    lo, hi = unique[i-1:i+1]
    return min(lo+(hi-lo)/2, np.nextafter(hi, lo))


def events(records, *, with_direction=False):
    n = 0
    rows = []
    for size, record in records:
        if record is not None:
            dest, (scores, target) = record
            a, b = paths(scores)
            split = (a < 0) != (b < 0)
            seed = np.broadcast_to(dest[:, 0]+n, target.shape)
            delta = ((b < 0).astype(float)-(a < 0))*target
            avg = (a+b < 0) != (a < 0)
            rows.append((seed[split], boundary(a, b)[split], delta[split], avg[split],
                         (b < 0)[split]))
        n += size
    if not rows:
        raise ValueError('no active training data')
    seed, cuts, changes, avg, increase = map(np.concatenate, zip(*rows))
    order = np.argsort(cuts, kind='stable')
    result = n, seed[order], cuts[order], changes[order], avg[order]
    return (*result, increase[order]) if with_direction else result


def train(out, records):
    n, seed, cuts, changes, avg = events(records)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample', 'seeds', 'split', 'threshold', 'switched', 'vs_base',
                     'vs_average', 'loo_min', 'loo_max'])
    ids = np.arange(n)
    blocks = [('all', ids), *[(f'quarter_{i+1}', b) for i, b in enumerate(np.array_split(ids, 4))]]
    for label, block in blocks:
        mask = np.isin(seed, block)
        s, c, d = seed[mask], cuts[mask], changes[mask]
        t = optimum(c, d)
        loo = [optimum(c[s != i], d[s != i]) for i in block]
        selected = c <= t
        norm = len(block)*COUNT*len(RHOS)*len(PATTERNS)*len(AGES)*2
        writer.writerow([label, len(block), len(c), t, selected.sum(), d[selected].sum()/norm,
                         (d[selected].sum()-d[avg[mask]].sum())/norm, min(loo), max(loo)])
    return optimum(cuts, changes)


def compare(scores, target, threshold):
    a, b = paths(scores)
    split = (a < 0) != (b < 0)
    switch = split & (boundary(a, b) <= threshold)
    selected = np.where(switch, b, a) < 0
    avg = a+b < 0
    def loss(x, y):
        return (x.astype(float)-y)*target
    delta = loss(selected, a < 0)
    ceiling = np.maximum(-loss(b < 0, a < 0), 0.)
    return np.stack([np.ones_like(a), split, switch, selected != avg, delta,
                     loss(selected, avg), loss(selected, b < 0), np.maximum(-delta, 0.),
                     np.maximum(delta, 0.), ceiling, loss(avg, a < 0)], axis=-1).mean(0)


def aggregate(n, record, threshold):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        np.add.at(result, (dest[:, 0], dest[:, 2]), compare(*terms, threshold))
    return result/(COUNT*len(RHOS)*len(AGES))


def capture(out, data, draws=20000):
    n = len(data)
    rng = np.random.default_rng(70506)
    counts = rng.multinomial(n, np.full(n, 1/n), size=draws)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['pattern', 'policy', 'net_fraction', 'lower', 'upper'])
    for i, label in enumerate(PATTERNS):
        gain = data[:, i, METRICS.index('ceiling')]
        denominator = counts @ gain
        if np.any(denominator <= 0):
            raise ValueError('undefined capture with zero gain ceiling')
        for key in ('vs_base', 'average_vs_base'):
            net = -data[:, i, METRICS.index(key)]
            bounds = np.quantile((counts @ net)/denominator, [.025, .975])
            writer.writerow([label, key, net.sum()/gain.sum(), *bounds])


def report(out, ratios, records, threshold):
    data = np.concatenate([aggregate(n, r, threshold) for n, r in records])
    capture(ratios, data)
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
            threshold = train(out, records(TRAIN))
        with open(sys.argv[5], 'w') as out:
            report(sys.stdout, out, records(TEST), threshold)
