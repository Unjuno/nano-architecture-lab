"""Add memory only to the estimated-dimension cutoff that selects .90 vs .94."""
import argparse
import csv
import itertools
import sys

import numpy as np

from freeze_gate import trace
from high_corr import decisions
from trend_gain import classify

# High-side entry and exit thresholds. All policies start from D >= 7 except
# the two static controls, which apply their own cutoff throughout.
RULES = {'live': (7., 7.), 'narrow': (7.25, 6.75), 'symmetric': (7.5, 6.5),
         'wide': (8., 6.), 'delay_entry': (8., 7.), 'delay_exit': (7., 6.),
         'static_low': (6.5, 6.5), 'static_high': (7.5, 7.5)}
ENTER, EXIT = np.array(list(RULES.values())).T[:, :, None]
FIELDS = ('dim_flips', 'high', 'switches', 'active', 'vs_none', 'dim_flip_diff',
          'switch_diff', 'risk_diff', 'added', 'removed')
DIMS = (5, 6, 8, 10)


def advance(pooled, previous):
    if previous is None:
        cutoff = np.where(ENTER == EXIT, ENTER, 7.)
    else:
        cutoff = np.where(previous, EXIT, ENTER)
    return pooled >= cutoff


def step(levels, overlap, pooled, high, bypass):
    high = advance(pooled, high)
    threshold = np.where(high, .90, .94) - .02*(bypass & (pooled >= 9))
    flat = classify(overlap) == 0
    bypass = flat & (overlap[:, -4:].mean(1) >= threshold-1e-12)
    masks, _, gain, _ = decisions(levels, overlap)
    return high, bypass, bypass | masks[-1], gain


def trial(dim, seed, center, amp, noise, batch=16, period=12):
    high = None
    bypass = np.zeros((len(RULES), batch), dtype=bool)
    rows = []
    data = trace(dim, seed, center, amp, noise, batch, period, raw_dim=True)
    for levels, overlap, pooled, g, p, s in data:
        last = high
        high, bypass, active, gain = step(levels, overlap, pooled, high, bypass)
        if last is not None:
            up = np.minimum(1., g*gain[:, None])
            change = ((up-g)*(p*(up+g)-2*s)).mean(1)
            added = (active & ~active[:1])*change
            removed = -(change*(~active & active[:1]))
            rows.append(np.stack([high != last, high, active != prior, active,
                                  active*change, added, removed], axis=-1).mean(1))
        prior = active
    avg = np.mean(rows, axis=0)
    return np.column_stack((avg[:, :5], (avg-avg[:1])[:, [0, 2, 4]], avg[:, 5:]))


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'center', 'amp', 'noise', 'mode', *FIELDS,
                     *[f+'_se' for f in FIELDS]])
    groups = []
    for dim in DIMS:
        cells = []
        for params in itertools.product((.9, .94), (.015, .035), (0., .1)):
            x = np.array([trial(dim, seed, *params) for seed in seeds])
            cells.append(x)
            write_rows(writer, (dim, *params), x)
        groups.append(np.mean(cells, 0))
        write_rows(writer, (dim, 'all', 'all', 'all'), groups[-1])
        out.flush()
    write_rows(writer, ('all',)*4, np.mean(groups, 0))


def write_rows(writer, key, x):
    stats = np.hstack((x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))))
    for method, row in zip(RULES, stats, strict=True):
        writer.writerow([*key, method, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(36400, 36432) if args.holdout else range(36300, 36316))
