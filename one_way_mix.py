"""Attenuate only strong base outputs disputed by the matched adjacent readout."""
import sys
from functools import partial
from multiprocessing import Pool

import numpy as np

from layout_midpoint import MID, STRONG, WEAK
from route_threshold import (AGES, COUNT, PATTERNS, RHOS, SEEDS, calibrate, check_levels,
                             coefficient, collect, contrasts, dataset, paths, read_levels,
                             read_scales, read_tables, simulate, write_report)

TEST = range(89000, 90024)
METRICS = ('active', 'down', 'up', 'vs_base', 'vs_both', 'up_minus_down', 'both_vs_base',
           'down_slope', 'down_quadratic', 'up_slope', 'up_quadratic', 'vs_swap',
           'swap_changed', 'vs_all_strong_at_mid', 'down_benefit', 'down_cost')


def compare(scores, linear, q):
    a, b = paths(scores)
    strong = a < 0
    down = strong & (b >= 0)
    up = ~strong & (b < 0)
    # Exchange the adjacent decision only if both partners can be attenuated.
    swapped = np.where(strong & strong[::-1], down[::-1], down)
    if len(a) != 2 or np.any(q < 0):
        raise ValueError('expected paired draws and nonnegative curvature')

    def coefficients(t):
        # L(t + r*(MID-t)) - L(t), linear and quadratic coefficients in r.
        h = MID-t
        return h*(linear+2*t*q), h*h*q

    ds, dq = coefficients(STRONG)
    us, uq = coefficients(WEAK)
    reduction = ds+dq
    d = down*reduction
    u = up*(us+uq)
    return np.stack([np.ones_like(d), down, up, d, -u, u-d, u+d, down*ds, down*dq,
                     up*us, up*uq, d-swapped*reduction, down != swapped, d-strong*reduction,
                     np.maximum(-d, 0.), np.maximum(d, 0.)], axis=-1).mean(0)


def aggregate(n, record):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        np.add.at(result, (dest[:, 0], dest[:, 2]), compare(*terms))
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records):
    data = np.concatenate([aggregate(n, r) for n, r in records])
    write_report(out, contrasts(data), METRICS)


def run(seeds, reporter):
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
        records = dataset(pool, scales, levels, training, (codebook, beta), seeds,
                          partial(simulate, with_loss=True))
        reporter(sys.stdout, records)


if __name__ == '__main__':
    run(TEST, report)
