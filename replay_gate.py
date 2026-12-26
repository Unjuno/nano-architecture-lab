"""Replay individual decisions from the live latch with one-step stale inputs."""
import csv
import sys

import numpy as np

from freeze_gate import trace, update

FIELDS = ('switch', 'corr_only', 'dim_only', 'either', 'neither', 'hold_both',
          'corr_new', 'dim_new', 'corr_risk', 'dim_risk')


def measure(prior, active, change):
    live, corr, dim, both = active[:4]
    flip = live != prior
    c, d = live != corr, live != dim
    return np.mean([flip, flip & c & ~d, flip & ~c & d, flip & c & d,
                    flip & ~c & ~d, flip & (both != live), ~flip & c, ~flip & d,
                    (corr.astype(float)-live)*change, (dim.astype(float)-live)*change], axis=1)


def trial(dim, seed, center, amplitude, noise, batch=16, period=12):
    previous = np.zeros(batch, dtype=bool)
    rows = []
    stream = trace(dim, seed, center, amplitude, noise, batch, period)
    for i, (levels, overlap, current, g, p, s) in enumerate(stream):
        latch, active, gain = update(levels, overlap, current, stale if i else current, previous)
        if i:
            up = np.minimum(1., g*gain[:, None])
            change = ((up-g)*(p*(up+g)-2*s)).mean(1)
            rows.append(measure(prior, active, change))
        previous, prior, stale = latch[0], active[0], current
    return np.mean(rows, axis=0)


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', *FIELDS, *[k+'_se' for k in FIELDS]])
    groups = []
    for dim in (5, 6, 8, 10):
        x = np.mean([[trial(dim, seed, center, amp, noise) for seed in seeds]
                     for center in (.9, .94) for amp in (.015, .035) for noise in (0., .1)], 0)
        groups.append(x)
    for dim, x in zip((5, 6, 8, 10, 'all'), [*groups, np.mean(groups, 0)]):
        stats = [*x.mean(0), *(x.std(0, ddof=1)/np.sqrt(len(x)))]
        writer.writerow([dim, *[f'{v:.10g}' for v in stats]])


if __name__ == '__main__':
    run(sys.stdout, range(36200, 36216))
