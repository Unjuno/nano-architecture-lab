"""Exhaustive duration/offset sweep with fixed key dimension and exact overlaps."""
import csv
import sys

import numpy as np

from route_window import KEEP, LENGTH, MID, PREFIX, RHOS, WIDTH, decisions, path_gate

BLOCKS = 14
SIZE = WIDTH*BLOCKS


def fixed(before, after, duration, ages, *, decay_only=False):
    """Compute only the retained slice: subsequent decay cancels in the ratio."""
    if duration <= 0 or np.any((ages < duration) | (ages > LENGTH-PREFIX)):
        raise ValueError('require complete pulse in the extended chain')
    # The transition into write LENGTH-KEEP has age KEEP+1.
    elapsed = ages[:, None]-np.arange(KEEP+SIZE, KEEP, -1)
    pulse = (elapsed >= 0) & (elapsed < duration)
    squared = np.where(pulse, after, before)**2
    gates = path_gate(squared, 10)[:, :-1]
    if decay_only:
        gates *= (1-MID**2)/(1-squared)
    energy = (gates**2).reshape(len(ages), BLOCKS, WIDTH).sum(-1)
    flags, share = decisions(energy, BLOCKS)
    return flags == (after > MID), share


def report(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['before', 'after', 'duration', 'method', 'onsets', 'opposite_count',
                     'first_age', 'last_age', 'min_share', 'max_share'])
    for before, after in (RHOS, RHOS[::-1]):
        for duration in range(1, 97):
            ages = np.arange(duration, LENGTH-PREFIX+1)
            for method in ('full', 'decay_only'):
                opposite, share = fixed(before, after, duration, ages,
                                        decay_only=method == 'decay_only')
                hits = ages[opposite]
                writer.writerow([before, after, duration, method, len(ages), len(hits),
                                 hits[0] if len(hits) else '', hits[-1] if len(hits) else '',
                                 f'{share.min():.12g}', f'{share.max():.12g}'])


if __name__ == '__main__':
    report(sys.stdout)
