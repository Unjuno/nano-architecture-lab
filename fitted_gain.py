"""Fit a common nonnegative gain by minimizing the clipped training loss."""
import csv
import sys
from functools import partial
from multiprocessing import Pool

import numpy as np

from bounded_gain import (AGES, COUNT, PATTERNS, RHOS, SCALE, SEEDS, TEST as TRAIN,
                          bounded_loss, calibrate, check_levels, collect, contrasts, dataset,
                          losses, read_levels, read_scales, read_tables, simulate, write_report)

TEST = range(95000, 96024)
METRICS = ('active', 'strong', 'vs_four', 'vs_previous', 'four_vs_previous', 'vs_none',
           'vs_uniform', 'vs_swap', 'lower', 'upper', 'right_slope', 'benefit', 'cost')


def coefficients(records, selector=None):
    """Sum linear and quadratic coefficients by seed and saturation point."""
    n = 0
    rows = []
    for size, record in records:
        if record is not None:
            dest, (pred, curvature, w, u, d, a, b) = record
            if selector is None:
                weak, high = losses(pred, curvature)
                selected = high < weak
            else:
                selected = selector(pred, curvature)
            strong = selected[..., None]
            keep = (w > 0) & (d != 0) & strong.any(0)
            seed = (dest[:, 0]+n)[np.nonzero(keep)[0]]
            stop = (2*(d[keep] > 0)-u[keep])/d[keep]
            linear = 2*w*d*(strong*(u*a-b)).mean(0)
            square = w*d**2*(strong*a).mean(0)
            rows.append((seed, stop, linear[keep], square[keep]))
        n += size
    if not rows:
        raise ValueError('no active training data')
    seed, stop, linear, square = map(np.concatenate, zip(*rows))
    knots, index = np.unique(stop, return_inverse=True)
    terms = np.zeros((n, len(knots), 2))
    np.add.at(terms, (seed, index), np.column_stack([linear, square]))
    return knots, terms


def optimum(knots, terms):
    """Check each piece's stationary point and both ends, including the final plateau."""
    linear, square = terms.T
    candidates = [0., *knots]
    low = 0.
    for j, high in enumerate(knots):
        q = square[j:].sum()
        if q > 0:
            vertex = -linear[j:].sum()/(2*q)
            if low < vertex < high:
                candidates.append(vertex)
        low = high
    t = np.sort(candidates)
    x = np.minimum(t[:, None], knots)
    risk = (x*(linear+x*square)).sum(-1)
    i = np.argmin(risk)
    return t[i], risk[i]


def train(out, records, selector=None):
    knots, terms = coefficients(records, selector)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample', 'seeds', 'scale', 'vs_none', 'first_stop', 'last_stop',
                     'loo_min', 'loo_max'])
    ids = np.arange(len(terms))
    for name, block in [('all', ids), *[(f'quarter_{i+1}', b)
                                        for i, b in enumerate(np.array_split(ids, 4))]]:
        total = terms[block].sum(0)
        scale, risk = optimum(knots, total)
        loo = [optimum(knots, total-terms[i])[0] for i in block]
        active = knots[np.any(total != 0, axis=1)]
        norm = len(block)*COUNT*len(RHOS)*len(AGES)*len(PATTERNS)
        writer.writerow([name, len(block), scale, risk/norm,
                         active[0] if len(active) else None, active[-1] if len(active) else None,
                         min(loo), max(loo)])
        if name == 'all':
            fitted = scale
    return fitted


def compare(pred, curvature, *terms, scale):
    weak, high = losses(pred, curvature)
    strong = high < weak
    full, slope, lower, upper = bounded_loss(scale, *terms)
    four = bounded_loss(4., *terms)[0]
    previous = bounded_loss(SCALE, *terms)[0]
    delta = strong*(full-four)
    return np.stack([np.ones_like(pred), strong, delta, strong*(full-previous),
                     strong*(four-previous), strong*full, (~strong)*(-full),
                     strong*full-strong[::-1]*full, strong & lower, strong & upper,
                     strong*slope, np.maximum(-delta, 0.), np.maximum(delta, 0.)],
                    axis=-1).mean(0)


def aggregate(n, record, scale):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        np.add.at(result, (dest[:, 0], dest[:, 2]), compare(*terms, scale=scale))
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records, scale):
    data = np.concatenate([aggregate(n, r, scale) for n, r in records])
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
        def records(seeds):
            return dataset(pool, scales, levels, training, codebook, seeds,
                           partial(simulate, with_blocks=True))
        with open(sys.argv[3], 'w') as out:
            scale = train(out, records(TRAIN))
        report(sys.stdout, records(TEST), scale)
