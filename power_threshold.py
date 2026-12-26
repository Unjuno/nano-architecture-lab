"""Test a frozen per-sequence power threshold after lag-six confirmation."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from dimension_shift import BEFORE, shift_keys, trace_keys
from key_chain import tangent_samples
from lag_gain import CELLS, eligibility
from persistent_gain import PAIRS
from rank_gain import perturb
from switch_power import powers

GAINS = (1., 1.09, 1.11, 1.13, 1.16, 1.19)
BANDS = ((2, 3), (1, 4), (0, 4), (0, 5))
FIELDS = ('vs_none', 'vs_full', 'vs_union', 'margin80', 'vs_shuffle', 'high_rate')
CUT = .78


def score(samples, active, change, effects, power):
    _, extra, allowed = eligibility(samples, active)
    high = (power[:, :-1].mean(1) < CUT) & allowed
    fraction = high.sum()/max(1, allowed.sum())
    lo, hi = effects[np.array(BANDS).T]
    effect = np.where(high, hi, lo)*allowed
    shuffled = (lo+fraction*(hi-lo))*allowed
    base = (change*active[0]).mean()
    union = (change*extra).mean()
    y = effect.mean(1)
    return np.column_stack([base+y, y, y-union, y-.8*union,
                            y-shuffled.mean(1), np.full_like(y, high.mean())])


def trial(old, new, rho, noise, seed, batch=16):
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)
    samples = tangent_samples(keys[:, 1:])
    trace = trace_keys(keys, old, new, 12, extra_gains=GAINS)
    tracker = powers(keys, range(BEFORE+1, keys.shape[1]), sigma=0.)
    return np.mean([score(samples[:, :n-2], *row, power)
                    for row, (n, power) in zip(trace, tracker, strict=True)], axis=0)


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['old', 'new', 'rho', 'noise', 'cut', 'low', 'high',
                     *FIELDS, *[f+'_se' for f in FIELDS]])
    with Pool(4) as pool:
        for pair in PAIRS:
            cells = np.array([pool.starmap(trial, [(*pair, *cell, seed)
                                                   for seed in range(38800, 38832)])
                              for cell in CELLS])
            for cell, x in zip((*CELLS, ('all', 'all')), [*cells, cells.mean(0)], strict=True):
                stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
                for (lo, hi), row in zip(BANDS, stats, strict=True):
                    writer.writerow([*pair, *cell, CUT, GAINS[lo], GAINS[hi],
                                     *[f'{v:.10g}' for v in row]])
            out.flush()


if __name__ == '__main__':
    run(sys.stdout)
