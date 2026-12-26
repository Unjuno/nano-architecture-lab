"""Combine two causal amplification decisions without a change label."""
import csv
import itertools
import sys

import numpy as np

from dimension_shift import SHIFTS, trace

FIELDS = ('active', 'vs_none', 'vs_full', 'vs_recent', 'vs_always')


def combine(active):
    full, _, recent, _, _ = active
    return np.stack([full, recent, full | recent, np.ones_like(full)])


def trial(old, new, rho, noise, seed, batch=16):
    rows = []
    for _, active, _, change in trace(old, new, rho, noise, seed, batch, 12):
        gates = combine(active)
        risk = (gates*change.mean(1)).mean(1)
        rows.append(np.column_stack([gates.mean(1), risk, risk-risk[0],
                                     risk-risk[1], risk-risk[-1]]))
    return np.mean(rows, axis=0)


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['old', 'new', 'rho', 'noise', 'mode', *FIELDS,
                     *[f+'_se' for f in FIELDS]])
    for old, new in (*SHIFTS, (5, 5), (6, 6), (8, 8), (10, 10)):
        cells = []
        for rho, noise in itertools.product((.91, .93), (0., .1)):
            x = np.array([trial(old, new, rho, noise, seed) for seed in seeds])
            cells.append((rho, noise, x))
        avg = np.mean([x for _, _, x in cells], axis=0)
        for rho, noise, x in [*cells, ('all', 'all', avg)]:
            stats = np.hstack((x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))))
            for name, row in zip(('full', 'recent', 'union', 'always'), stats, strict=True):
                writer.writerow([old, new, rho, noise, name, *[f'{v:.10g}' for v in row]])
        out.flush()


if __name__ == '__main__':
    run(sys.stdout, range(37100, 37116))
