"""Measure ranking quality at a fixed half quota, with exact tie averaging."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from dimension_shift import BEFORE, shift_keys, trace_keys
from disjoint_gain import estimate
from key_chain import tangent_samples
from lag_gain import CELLS, eligibility
from rank_gain import perturb

RULES = ('level', 'lag6', 'lag12', 'history', 'oracle')
PAIRS = ((5, 5), (5, 10), (6, 8))


def advantage(scores, delta):
    """Error relative to random allocation among eligible sequences, summed."""
    n = len(delta)
    if n < 2:
        return np.zeros(len(scores))
    # Top floor(n/2) plus half weight on the middle item for odd n.
    pivot = np.partition(scores, n//2, axis=1)[:, n//2, None]
    above = scores > pivot
    tied = scores == pivot
    weight = (n/2-above.sum(1))/tied.sum(1)
    return (above+tied*weight[:, None]-.5) @ delta


def trial(old, new, rho, noise, seed, batch=16):
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)
    samples = tangent_samples(keys[:, 1:])
    rows = []
    trace = trace_keys(keys, old, new, 12, extra_gains=(1.11, 1.13))
    for n, (active, _, effects) in enumerate(trace, BEFORE+1):
        prefix = samples[:, :n-2]
        d, _, allowed = eligibility(prefix, active)
        x = prefix[allowed]
        delta = (effects[1]-effects[0])[allowed]
        now = estimate(x[:, -10:])
        scores = np.stack([d[allowed], now-estimate(x[:, -16:-6]),
                           now-estimate(x[:, -22:-12]), now-estimate(x[:, :-12]),
                           -delta])
        rows.append(advantage(scores, delta)/batch)
    return np.mean(rows, axis=0)


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['old', 'new', 'rho', 'noise', 'rule', 'vs_shuffle', 'vs_shuffle_se'])
    with Pool(4) as pool:
        for pair in PAIRS:
            cells = np.array([pool.starmap(trial, [(*pair, *cell, seed)
                                                   for seed in range(38500, 38564)])
                              for cell in CELLS])
            for cell, x in zip((*CELLS, ('all', 'all')), [*cells, cells.mean(0)], strict=True):
                for rule, y in zip(RULES, x.T, strict=True):
                    writer.writerow([*pair, *cell, rule, f'{y.mean():.10g}',
                                     f'{y.std(ddof=1)/np.sqrt(len(y)):.10g}'])


if __name__ == '__main__':
    run(sys.stdout)
