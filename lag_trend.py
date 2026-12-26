"""Does change in estimated dimension predict where a larger gain helps?"""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from dimension_shift import BEFORE, shift_keys, trace_keys
from disjoint_gain import estimate
from key_chain import tangent_samples
from lag_gain import CELLS, eligibility
from persistent_gain import PAIRS
from rank_gain import perturb

GAINS = (1.09, 1.11, 1.13, 1.16)
BANDS = ((1, 2), (0, 3))
RULES = ('level', 'lag6', 'lag12', 'history', 'reverse6')
FIELDS = ('vs_none', 'vs_full', 'vs_union', 'margin80', 'vs_shuffle',
          'vs_level', 'high_rate', 'mixed_rate')


def decisions(samples, active):
    d, extra, allowed = eligibility(samples, active)
    now = estimate(samples[:, -10:])
    rising = now > estimate(samples[:, -16:-6])
    high = np.stack([d >= 6.5, rising, now > estimate(samples[:, -22:-12]),
                     now > estimate(samples[:, :-12]), ~rising])
    return extra, allowed, high


def score(samples, active, change, partial):
    extra, allowed, high = decisions(samples, active)
    count = allowed.sum()
    selected = high & allowed
    n = selected.sum(1)
    fraction = n/max(1, count)
    base = (change*active[0]).mean()
    union = (change*extra).mean()
    low, upper = partial[np.array(BANDS).T]
    delta = upper-low
    effect = (low*allowed).mean(1)[:, None] + (delta @ selected.T)/len(allowed)
    shuffled = (low*allowed).mean(1)[:, None] + (delta*allowed).mean(1)[:, None]*fraction
    return np.stack([base+effect, effect, effect-union, effect-.8*union,
                     effect-shuffled, effect-effect[:, :1],
                     np.broadcast_to(selected.mean(1), effect.shape),
                     np.broadcast_to((n > 0) & (n < count), effect.shape)], axis=-1)


def trial(old, new, rho, noise, seed, batch=16):
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)
    samples = tangent_samples(keys[:, 1:])
    trace = trace_keys(keys, old, new, 12, extra_gains=GAINS)
    return np.mean([score(samples[:, :n-2], *row)
                    for n, row in enumerate(trace, BEFORE+1)], axis=0)


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['old', 'new', 'rho', 'noise', 'low', 'high', 'rule',
                     *FIELDS, *[f+'_se' for f in FIELDS]])
    with Pool(4) as pool:
        for pair in PAIRS:
            cells = np.array([pool.starmap(trial, [(*pair, *cell, seed)
                                                   for seed in range(38400, 38432)])
                              for cell in CELLS])
            for cell, x in zip((*CELLS, ('all', 'all')), [*cells, cells.mean(0)], strict=True):
                stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
                for (lo, hi), block in zip(BANDS, stats, strict=True):
                    for rule, row in zip(RULES, block, strict=True):
                        writer.writerow([*pair, *cell, GAINS[lo], GAINS[hi], rule,
                                         *[f'{v:.10g}' for v in row]])
            out.flush()


if __name__ == '__main__':
    run(sys.stdout)
