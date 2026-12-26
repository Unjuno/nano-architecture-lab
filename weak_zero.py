"""Suppress weak corrections, retaining the original strong/weak classifier."""
import numpy as np

from one_way_mix import (AGES, COUNT, PATTERNS, RHOS, STRONG, WEAK, contrasts, paths,
                         run, write_report)

TEST = range(91400, 92424)
METRICS = ('active', 'weak', 'weak_agree', 'half_vs_base', 'zero_vs_base', 'zero_vs_half',
           'zero_vs_none', 'zero_vs_strong', 'zero_vs_swap', 'swap_changed',
           'agree_vs_half', 'disputed_vs_half', 'weak_slope_zero', 'strong_slope_current',
           'weak_curvature', 'strong_curvature', 'benefit', 'cost')


def compare(scores, linear, q):
    a, b = paths(scores)
    if len(a) != 2 or np.any(q < 0):
        raise ValueError('expected paired draws and nonnegative curvature')
    weak = a >= 0
    agree = weak & (b >= 0)

    def loss(t):
        return t*(linear+t*q)

    base, half, full = loss(WEAK), loss(WEAK/2), loss(STRONG)
    zero_vs_half = weak*(-half)
    strong = ~weak
    kept = strong*full
    return np.stack([np.ones_like(a), weak, agree, weak*(half-base), weak*(-base),
                     zero_vs_half, kept, weak*(-full), kept-strong[::-1]*full,
                     weak != weak[::-1], agree*(-half), (weak & ~agree)*(-half),
                     weak*linear, strong*(linear+2*STRONG*q), weak*q, strong*q,
                     np.maximum(-zero_vs_half, 0.), np.maximum(zero_vs_half, 0.)],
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
    run(TEST, report)
