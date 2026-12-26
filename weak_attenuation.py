"""Halve weak corrections disputed by the adjacent readout on the same history."""
import numpy as np

from one_way_mix import (AGES, COUNT, MID, PATTERNS, RHOS, WEAK, contrasts, paths, run,
                         write_report)

TEST = range(90200, 91224)
METRICS = ('active', 'weak', 'selected', 'vs_base', 'vs_all_weak', 'all_weak_vs_base',
           'vs_swap', 'swap_changed', 'vs_zero', 'vs_mid', 'benefit', 'cost', 'slope',
           'quadratic', 'vs_uniform')


def compare(scores, linear, q):
    a, b = paths(scores)
    if len(a) != 2 or np.any(q < 0):
        raise ValueError('expected paired draws and nonnegative curvature')
    weak = a >= 0
    selected = weak & (b < 0)
    swapped = np.where(weak & weak[::-1], selected[::-1], selected)

    def change(t):
        return (t-WEAK)*(linear+(t+WEAK)*q)

    half = change(WEAK/2)
    d = selected*half
    all_weak = weak*half
    slope = selected*(-WEAK/2)*(linear+2*WEAK*q)
    curvature = selected*(WEAK/2)**2*q
    return np.stack([np.ones_like(d), weak, selected, d, d-all_weak, all_weak,
                     d-swapped*half, selected != swapped, d-selected*change(0.),
                     d-selected*change(MID), np.maximum(-d, 0.), np.maximum(d, 0.),
                     slope, curvature], axis=-1).mean(0)


def aggregate(n, record):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        np.add.at(result[..., :-1], (dest[:, 0], dest[:, 2]), compare(*terms))
        # Exact expectation for a uniform subset of equal size per seed and pattern.
        def column(k):
            return result[..., METRICS.index(k)]
        weak = column('weak')
        rate = np.divide(column('selected'), weak, out=np.zeros_like(weak), where=weak > 0)
        result[..., -1] = column('vs_base')-rate*column('all_weak_vs_base')
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records):
    data = np.concatenate([aggregate(n, r) for n, r in records])
    write_report(out, contrasts(data), METRICS)


if __name__ == '__main__':
    run(TEST, report)
