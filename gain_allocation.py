"""Separate mean amplification, gain dispersion and within-batch assignment."""
import csv
import sys

import numpy as np

from adaptive_gain import coefficients, dimensions, multipliers
from age_gate import prefixes
from compressed_power import LENGTHS
from key_switch import path_gate, streams

FIELDS = ('constant', 'dispersion', 'assignment', 'total')


def decompose(x, slope, curve):
    """Average over all permutations, including assignments with fixed points."""
    mean = x.mean()
    constant = mean*slope.mean() + mean**2*curve.mean()
    dispersion = x.var()*curve.mean()
    total = (x*slope + x*x*curve).mean()
    return np.array([constant, dispersion, total-constant-dispersion, total])


def trial(dim, seed):
    rows = []
    for old, new, keys in streams(dim, seed):
        if old == new:
            continue
        for n, p, s in prefixes(keys, LENGTHS):
            k = keys[:, 1:n+1]
            after, pooled = dimensions(k)
            x = multipliers(after, pooled)['adaptive'] - 1
            sq = np.clip((k[:, 1:]*k[:, :-1]).sum(-1)**2, 0., 1.)
            _, slope, curve = coefficients(path_gate(sq, after), p[:, 1:], s[:, 1:])
            rows.append(decompose(x, slope, curve))
    return np.mean(rows, axis=0)


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', *FIELDS, *[k+'_se' for k in FIELDS]])
    for dim in (15, 12, 10, 5):
        x = np.array([trial(dim, s) for s in range(31800, 31864)])
        stats = [*x.mean(0), *(x.std(0, ddof=1)/np.sqrt(len(x)))]
        writer.writerow([dim, *[f'{v:.10g}' for v in stats]])


if __name__ == '__main__':
    run(sys.stdout)
