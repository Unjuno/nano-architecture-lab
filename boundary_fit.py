"""Minimize training decision loss over all representable switching regions."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from shrink_read import (AGES, COUNT, PATTERNS, RHOS, SEEDS, TRAIN, calibrate,
                         check_levels, coefficient, collect, contrasts, dataset,
                         innovation, read_scales, read_tables, write_report)
from switch_fit import switchable

TEST = range(65600, 66624)

METRICS = ('active', 'changed_mean', 'changed_half', 'changed_unit', 'vs_mean',
           'vs_half', 'vs_unit', 'vs_swap', 'regret')


def transitions(mean, x):
    """First float64 alpha whose strict negative decision differs from alpha=0."""
    mean, x = np.broadcast_arrays(np.asarray(mean, float), np.asarray(x, float))
    if not switchable(mean, x).all():
        raise ValueError('expected only switching paths')
    # Nonnegative floating-point values have the same order as their bit patterns.
    # Search the evaluated decision to handle ties and rounding near -mean/x.
    lo = np.zeros(mean.shape, dtype=np.int64)
    hi = np.ones(mean.shape).view(np.int64)
    while np.any(hi-lo > 1):
        mid = lo+(hi-lo)//2
        changed = (mean+mid.view(float)*x < 0) != (mean < 0)
        lo, hi = np.where(changed, lo, mid), np.where(changed, mid, hi)
    return hi.view(float)


def events(records, beta):
    rows = []
    offset = 0
    for n, record in records:
        if record is not None:
            dest, terms = record
            x = innovation(beta, *terms[:4])
            mean, target = terms[4:6]
            mask = switchable(mean, x)
            seed = np.broadcast_to(dest[:, 0]+offset, x.shape)
            # A negative innovation switches weak to strong, incurring Y.
            delta = np.where(x < 0, target, -target)
            rows.append((seed[mask], np.broadcast_to(mean, x.shape)[mask], x[mask], delta[mask]))
        offset += n
    if not rows:
        return offset, np.empty(0, int), np.empty(0), np.empty(0)
    seed, mean, x, delta = map(np.concatenate, zip(*rows))
    cuts = transitions(mean, x)
    order = np.argsort(cuts, kind='stable')
    return offset, seed[order], cuts[order], delta[order]


def optimum(cuts, delta):
    """Scan sorted changes, combining coincident decisions before comparing risks."""
    if not len(cuts):
        return 0., 0., 1., 0.
    if np.any(np.diff(cuts) < 0):
        raise ValueError('unsorted cuts')
    changes, indices = np.unique(cuts, return_index=True)
    risk = np.r_[0., np.cumsum(np.add.reduceat(delta.astype(np.longdouble), indices))]
    i = np.argmin(risk)
    lower = changes[i-1] if i else 0.
    upper = np.nextafter(changes[i], 0.) if i < len(changes) else 1.
    alpha = lower+(upper-lower)/2
    return alpha, lower, upper, float(risk[i])


def train(out, records, beta):
    n, seed, cuts, delta = events(records, beta)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample', 'seeds', 'switchable', 'alpha', 'lower', 'upper',
                     'vs_mean', 'vs_half', 'vs_unit', 'loo_min', 'loo_max'])
    result = optimum(cuts, delta)[0]
    for name, ids in [('all', np.arange(n)), *[(f'quarter_{i+1}', ids)
                                              for i, ids in enumerate(np.array_split(np.arange(n), 4))]]:
        keep = np.isin(seed, ids)
        s, c, d = seed[keep], cuts[keep], delta[keep]
        a, lo, hi, _ = optimum(c, d)
        scale = len(ids)*COUNT*len(RHOS)*len(PATTERNS)*len(AGES)*2
        def difference(b):
            return (((c <= a).astype(float)-(c <= b))*d).sum()/scale
        loo = [optimum(c[s != j], d[s != j])[0] for j in ids]
        writer.writerow([name, len(ids), len(c), a, lo, hi, difference(0.), difference(.5),
                         difference(1.), min(loo), max(loo)])
    return result


def aggregate(n, record, beta, alpha):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        x = innovation(beta, *terms[:4])
        mean, target = terms[4:6]
        selected = mean+alpha*x < 0
        controls = [mean < 0, mean+.5*x < 0, mean+x < 0]
        def vs(other):
            return (selected.astype(float)-other)*target
        values = np.stack([np.ones_like(x), *(selected != f for f in controls),
                           *(vs(f) for f in controls), vs(selected[::-1]), vs(target < 0)],
                          axis=-1).mean(0)
        np.add.at(result, (dest[:, 0], dest[:, 2]), values)
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records, beta, alpha):
    data = np.concatenate([aggregate(n, r, beta, alpha) for n, r in records])
    write_report(out, contrasts(data), METRICS)


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    with open(sys.argv[2]) as stream:
        beta = coefficient(stream)
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        records = dataset(pool, scales, levels, training, TRAIN)
        with open(sys.argv[3], 'w') as out:
            alpha = train(out, records, beta)
        report(sys.stdout, dataset(pool, scales, levels, training, TEST), beta, alpha)
