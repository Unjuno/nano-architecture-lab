"""Attribute changes in recall to targets written before and after a rank shift."""
import csv
import itertools
import sys

import numpy as np

from dimension_shift import BEFORE, METHODS, SHIFTS, trace

FIELDS = ('vs_full', 'before', 'after', 'before_contribution', 'after_contribution')


def trial(old, new, rho, noise, seed, batch=16):
    rows = []
    for _, active, _, change in trace(old, new, rho, noise, seed, batch, 12):
        diff = active.astype(float)-active[:1]
        before = diff*change[:, :BEFORE].mean(1)
        after = diff*change[:, BEFORE:].mean(1)
        weight = BEFORE/change.shape[1]
        rows.append(np.stack([diff*change.mean(1), before, after, weight*before,
                              (1-weight)*after], axis=-1).mean(1))
    return np.mean(rows, axis=0)


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['old', 'new', 'mode', *FIELDS, *[f+'_se' for f in FIELDS]])
    for old, new in SHIFTS:
        cells = itertools.product((.91, .93), (0., .1))
        x = np.mean([[trial(old, new, rho, noise, seed) for seed in seeds]
                     for rho, noise in cells], axis=0)
        stats = np.hstack((x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))))
        for method, row in zip(METHODS, stats, strict=True):
            writer.writerow([old, new, method, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    run(sys.stdout, range(36900, 36932))
