"""Apply per-block multiplier limits before scoring strong corrections."""
import sys
from functools import partial
from multiprocessing import Pool

import numpy as np

from strong_double import (AGES, COUNT, PATTERNS, RHOS, SEEDS, calibrate, check_levels,
                           collect, contrasts, dataset, losses, read_levels, read_scales,
                           read_tables, simulate, write_report)

TEST = range(93800, 94824)
SCALE = 2.5
METRICS = ('active', 'strong', 'vs_two', 'vs_uniform', 'vs_none', 'vs_swap',
           'vs_extrapolation', 'lower', 'upper', 'uniform_lower', 'uniform_upper',
           'benefit', 'cost', 'right_slope', 'quadratic')


def bounded_change(scale, local, gain):
    raw = local+scale*gain
    clipped = np.clip(raw, 0., 2.)
    # Preserve small increments exactly where the bounds are inactive.
    change = np.where(raw == clipped, scale*gain, clipped-local)
    return raw, clipped, change


def bounded_loss(scale, weights, local, gain, a, b):
    raw, clipped, change = bounded_change(scale, local, gain)
    lower = (raw < 0) & (weights > 0)
    upper = (raw > 2) & (weights > 0)
    loss = (weights*change*((2*local+change)*a-2*b)).sum(-1)
    interior = ((raw > 0) | ((raw == 0) & (gain > 0))) & (
        (raw < 2) | ((raw == 2) & (gain < 0)))
    slope = (2*weights*gain*interior*(clipped*a-b)).sum(-1)
    return loss, slope, lower.any(-1), upper.any(-1)


def compare(pred, curvature, weights, local, gain, a, b):
    weak, high = losses(pred, curvature)
    strong = high < weak
    terms = weights, local, gain, a, b
    previous = bounded_loss(2., *terms)[0]
    full, slope, lower, upper = bounded_loss(SCALE, *terms)
    chosen = strong*full
    delta = strong*(full-previous)
    q = (weights*gain**2*a).sum(-1)
    linear = (2*weights*gain*(local*a-b)).sum(-1)
    extra = full-SCALE*(linear+SCALE*q)
    return np.stack([np.ones_like(pred), strong, delta, chosen-full, chosen,
                     chosen-strong[::-1]*full, strong*extra, strong & lower, strong & upper,
                     np.broadcast_to(lower, strong.shape), np.broadcast_to(upper, strong.shape),
                     np.maximum(-delta, 0.), np.maximum(delta, 0.), strong*slope, strong*q],
                    axis=-1).mean(0)


def aggregate(n, record):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        np.add.at(result, (dest[:, 0], dest[:, 2]), compare(*terms))
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records):
    data = np.concatenate([aggregate(n, r) for n, r in records])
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
        report(sys.stdout, dataset(pool, scales, levels, training, codebook, TEST,
                                   partial(simulate, with_blocks=True)))
