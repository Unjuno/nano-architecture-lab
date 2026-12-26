"""Decompose dual-window confirmation into lag and within-sequence dependence."""
import csv
import itertools
import sys

import numpy as np

from dimension_shift import BEFORE, shift_keys, trace_keys
from disjoint_gain import estimate
from key_chain import tangent_samples
from rank_gain import perturb

LAGS = (1, 6, 12)
FIELDS = ('single', 'extra', 'unpaired_rate', 'pairing_rate', 'vs_none', 'vs_full',
          'unpaired_risk', 'pairing_risk', 'vs_single', 'margin80')


def decompose(x, allowed, delta, base):
    full = estimate(x)
    recent = (estimate(x[:, -10:]) > full) & allowed
    earlier = np.stack([estimate(x[:, -10-lag:-lag]) for lag in LAGS])
    both = recent & (earlier > full)
    # Average over every other sequence at the same lag, retaining this
    # sequence's own reference dimension, current vote and recall error.
    if len(full) < 2:
        raise ValueError('need at least two sequences')
    votes = (earlier[:, :, None] > full[None, None, :]).sum(1)
    unpaired = recent*(votes-(earlier > full))/(len(full)-1)
    age = unpaired-recent
    pairing = both-unpaired
    extra = both*delta
    return np.stack([np.broadcast_to(recent, both.shape), both, age, pairing,
                     base+extra, extra, age*delta, pairing*delta, extra-recent*delta,
                     extra-.8*allowed*delta], axis=-1).mean(1)

def trial(old, new, rho, noise, seed, batch=16):
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)
    samples = tangent_samples(keys[:, 1:])
    rows = []
    for n, (_, active, _, change) in enumerate(trace_keys(keys, old, new, 12), BEFORE+1):
        delta = change.mean(1)
        rows.append(decompose(samples[:, :n-2], active[2] & ~active[0],
                              delta, active[0]*delta))
    return np.mean(rows, axis=0)


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['old', 'new', 'rho', 'noise', 'lag', *FIELDS,
                     *[f+'_se' for f in FIELDS]])
    for old, new in ((5, 5), (5, 10), (6, 8)):
        cells = []
        for rho, noise in itertools.product((.91, .93), (0., .1)):
            x = np.array([trial(old, new, rho, noise, seed) for seed in seeds])
            cells.append((rho, noise, x))
        avg = np.mean([x for _, _, x in cells], axis=0)
        for rho, noise, x in [*cells, ('all', 'all', avg)]:
            stats = np.hstack((x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))))
            for lag, row in zip(LAGS, stats, strict=True):
                writer.writerow([old, new, rho, noise, lag, *[f'{v:.10g}' for v in row]])
        out.flush()


if __name__ == '__main__':
    run(sys.stdout, range(37900, 37932))
