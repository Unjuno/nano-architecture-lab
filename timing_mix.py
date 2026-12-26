"""Identify the range of rising-correlation weights satisfying every margin."""
import csv
import sys

import numpy as np

from dual_rank import DIMS
from timing_gate import FIELDS, LAGS, trial


def bounds(margins):
    """Final axes index conditions and then falling/rising. Empty if low > high."""
    falling, rising = np.moveaxis(np.asarray(margins), -1, 0)
    slope = rising-falling
    root = np.divide(-falling, slope, out=np.zeros_like(slope, dtype=float), where=slope != 0)
    low = np.where(slope < 0, root, 0.).max(-1)
    high = np.where(slope > 0, root, 1.).min(-1)
    low = np.where(((slope == 0) & (falling > 0)).any(-1), np.inf, low)
    return np.maximum(0., low), np.minimum(1., high)


def sample(seed):
    rows = {}
    for noise in (0., .1):
        for dim in DIMS:
            scores = trial(dim, seed, noise)
            for lag in LAGS:
                rows[noise, dim, lag] = [scores[lag, d, 'all'][FIELDS.index('margin')]
                                         for d in ('falling', 'rising')]
    return rows


def run(out):
    trials = [sample(seed) for seed in range(34000, 34032)]
    keys = list(trials[0])
    x = np.array([[t[k] for k in keys] for t in trials])
    mean = x.mean(0)
    rng = np.random.default_rng(34100)
    boot = x[rng.integers(len(x), size=(2000, len(x)))].mean(1)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['noise', 'lag', 'low', 'high', 'low_p025', 'low_p975',
                     'high_p025', 'high_p975', 'empty_rate', 'half_pass_rate'])
    for noise in (0., .1, 'all'):
        for lag in (*LAGS, 'all'):
            idx = [i for i, (n, _, l) in enumerate(keys)
                   if noise in (n, 'all') and lag in (l, 'all')]
            lo, hi = bounds(boot[:, idx])
            stats = [*bounds(mean[idx]), *np.quantile(lo, [.025, .975]),
                     *np.quantile(hi, [.025, .975]), (lo > hi).mean(),
                     ((lo <= .5) & (hi >= .5)).mean()]
            writer.writerow([noise, lag, *[f'{v:.10g}' for v in stats]])


if __name__ == '__main__':
    run(sys.stdout)
