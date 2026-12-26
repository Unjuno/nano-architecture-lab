"""Move the correlation switch relative to a fixed subspace rotation."""
import argparse
import csv
import sys

import numpy as np

from adaptive_gain import GAIN
from dual_rank import DIMS
from gain_interval import observations
from key_switch import OFFSETS
from tier_gain import gains

LAGS = (0, -8, 8)
FIELDS = ('active', 'vs_none', 'fixed', 'margin', 'vs_sync', 'mask', 'response',
          'flip', 'always_113')


def readout(g, p, s, levels):
    def delta(a):
        up = np.minimum(1., g*a)
        return ((up-g)*(p*(up+g)-2*s)).mean(1)

    active = (gains(levels)['strict'] > 1).astype(float)
    return active, delta(1.13), delta(GAIN)


def compare(current, sync, dim):
    mask, response, fixed = current
    m0, r0, _ = sync
    effect = mask*response
    limit = .8*fixed if dim == 15 else .0001
    # Average both orders of replacing the mask and the potential response.
    selection = (mask-m0)*(response+r0)/2
    change = (response-r0)*(mask+m0)/2
    return np.mean([mask, effect, fixed, effect-limit, effect-m0*r0,
                    selection, change, np.abs(mask-m0), response], axis=1)


def trial(dim, seed, noise, batch=32):
    rows = {}
    for lag in LAGS:
        seq = [readout(*args) for args in observations(dim, seed, noise, batch, lag=lag)]
        if lag == 0:
            sync = seq
        paired = np.array([compare(a, b, dim) for a, b in zip(seq, sync, strict=True)])
        by_direction = paired.reshape(2, len(OFFSETS), len(FIELDS))
        rows[lag, 'both', 'all'] = paired.mean(0)
        for direction, scores in zip(('rising', 'falling'), by_direction):
            rows[lag, direction, 'all'] = scores.mean(0)
            for offset, score in zip(OFFSETS, scores):
                rows[lag, direction, offset] = score
    return rows


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['noise', 'dim', 'lag', 'direction', 'offset', *FIELDS,
                     *[f+'_se' for f in FIELDS]])
    for noise in (.1, 0.):
        for dim in DIMS:
            trials = [trial(dim, seed, noise) for seed in seeds]
            for key in trials[0]:
                x = np.array([t[key] for t in trials])
                stats = [*x.mean(0), *(x.std(0, ddof=1)/np.sqrt(len(x)))]
                writer.writerow([noise, dim, *key, *[f'{v:.10g}' for v in stats]])
            out.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(33800, 33832) if args.holdout else range(33700, 33716))
