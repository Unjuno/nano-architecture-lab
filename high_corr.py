"""Factorial relaxation of spectral thresholds during sustained high correlation."""
import argparse
import csv
import sys

import numpy as np

from adaptive_gain import GAIN
from dual_rank import DIMS
from gain_interval import observations
from key_switch import OFFSETS
from timing_gate import LAGS
from trend_gain import classify

METHODS = ('base', 'full', 'short', 'both')
FIELDS = ('eligible', 'active', 'blocked_full', 'blocked_short', 'blocked_both',
          'vs_none', 'fixed', 'margin', 'vs_base', 'interaction')


def decisions(levels, overlap):
    label = classify(overlap)
    eligible = (label == 0) & (overlap[:, -4:].mean(1) >= .9)
    full, short = levels[0] >= .03**2, levels[1] >= .02**2
    loose_full = full | (eligible & (levels[0] >= .02**2))
    loose_short = short | (eligible & (levels[1] >= .01**2))
    masks = np.stack([full & short, loose_full & short,
                      full & loose_short, loose_full & loose_short])
    blocked = np.stack([eligible & ~full & short, eligible & full & ~short,
                        eligible & ~full & ~short])
    return masks, blocked, np.where(label == 2, 1.17, 1.13), eligible


def score(g, p, s, levels, overlap, dim):
    masks, blocked, gain, eligible = decisions(levels, overlap)

    def delta(multiplier):
        up = np.minimum(1., g*multiplier)
        return ((up-g)*(p*(up+g)-2*s)).mean(1)

    fixed = delta(GAIN).mean()
    limit = .8*fixed if dim == 15 else .0001
    effect = (masks*delta(gain[:, None])).mean(1)
    interaction = effect[3]-effect[2]-effect[1]+effect[0]
    return np.array([[eligible.mean(), active, *blocked.mean(1), d, fixed, d-limit,
                      d-effect[0], interaction] for active, d in zip(masks.mean(1), effect)])


def trial(dim, seed, noise, lag, batch=32):
    seq = observations(dim, seed, noise, batch, lag=lag, with_overlap=True)
    rows = np.array([score(*args, dim) for args in seq])
    rows = rows.reshape(2, len(OFFSETS), len(METHODS), len(FIELDS))
    return np.concatenate([rows.mean(1, keepdims=True), rows], axis=1)


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['noise', 'dim', 'lag', 'direction', 'offset', 'method', *FIELDS,
                     *[f+'_se' for f in FIELDS]])
    for noise in (0., .1):
        for dim in DIMS:
            for lag in LAGS:
                x = np.array([trial(dim, seed, noise, lag) for seed in seeds])
                stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], -1)
                for direction, block in zip(('rising', 'falling'), stats, strict=True):
                    for offset, cell in zip(('all', *OFFSETS), block, strict=True):
                        if offset != 'all' and (lag != 8 or direction != 'falling'):
                            continue
                        for method, row in zip(METHODS, cell, strict=True):
                            writer.writerow([noise, dim, lag, direction, offset, method,
                                             *[f'{v:.10g}' for v in row]])
                out.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(34700, 34732) if args.holdout else range(34600, 34616))
