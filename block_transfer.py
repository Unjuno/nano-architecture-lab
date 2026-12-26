"""Check frozen block scales at unknown, unaligned value reversals."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from block_scale import LENGTH, RULES, simulate
from tail_scale import read_scales

LABELS = ('positive_start', 'negative_start', 'iid')
FIELDS = ('vs_native', 'vs_recent', 'vs_block96', 'vs_block24')


def schedules(seed, batch, flips):
    # The last reversal is shared in the 1- and 3-reversal experiments.
    rng = np.random.default_rng([seed, 47])
    last = rng.integers(480, 673, size=(batch, 1))
    boundaries = [last]
    if flips == 3:
        boundaries.extend([rng.integers(96, 241, size=(batch, 1)),
                           rng.integers(288, 433, size=(batch, 1))])
    elif flips != 1:
        raise ValueError('expected one or three reversals')
    changes = sum(np.arange(LENGTH) >= boundary for boundary in boundaries)
    mean = np.where(changes % 2, -.4, .4)
    return mean, -mean


def trial(seed, rho, flips, scales, batch=8):
    x = simulate(seed, rho, schedules(seed, batch, flips), scales, batch)
    diff = x[:, :, 0]-x[RULES.index('block24'), :, 0]
    return np.concatenate([x, diff[..., None]], axis=-1)


def run(out, selection):
    scales = read_scales(selection)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'flips', 'corr', 'rule', *FIELDS, *[f+'_se' for f in FIELDS]])
    with Pool(4) as pool:
        for rho in (.93, .98):
            for flips in (1, 3):
                x = np.array(pool.starmap(trial, [(seed, rho, flips, scales)
                                                  for seed in range(41400, 41464)]))
                stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
                for name, table in zip(RULES, stats, strict=True):
                    for label, row in zip(LABELS, table, strict=True):
                        writer.writerow([rho, flips, label, name, *[f'{v:.10g}' for v in row]])
                out.flush()


if __name__ == '__main__':
    run(sys.stdout, sys.stdin)
