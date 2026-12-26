"""Independent factorial confirmation at fixed extra gain 1.19."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from dimension_shift import BEFORE, shift_keys, trace_keys
from key_chain import tangent_samples
from lag_gain import CELLS, eligibility
from persistent_gain import PAIRS
from power_threshold import CUT
from rank_gain import perturb
from streaming_power import means

RULES = ('always', 'lag6', 'power', 'both')
FIELDS = ('vs_none', 'vs_full', 'vs_union', 'margin80', 'vs_both', 'rate')


def score(samples, active, change, effects, power):
    return score_mean(samples, active, change, effects, power[:, :-1].mean(1))


def score_mean(samples, active, change, effects, mean_power):
    _, extra, allowed = eligibility(samples, active)
    weak = mean_power < CUT
    masks = np.stack([extra, allowed, extra & weak, allowed & weak])
    base = (change*active[0]).mean()
    union = (change*extra).mean()
    y = (masks*effects[0]).mean(1)
    return np.column_stack([base+y, y, y-union, y-.8*union, y-y[-1], masks.mean(1)])


def trial(old, new, rho, noise, seed, batch=16):
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)
    samples = tangent_samples(keys[:, 1:])
    trace = trace_keys(keys, old, new, 12, extra_gains=(1.19,))
    tracker = means(keys, range(BEFORE+1, keys.shape[1]))
    return np.mean([score_mean(samples[:, :n-2], *row, power)
                    for row, (n, power) in zip(trace, tracker, strict=True)], axis=0)


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['old', 'new', 'rho', 'noise', 'rule',
                     *FIELDS, *[f+'_se' for f in FIELDS]])
    with Pool(4) as pool:
        for pair in PAIRS:
            cells = np.array([pool.starmap(trial, [(*pair, *cell, seed)
                                                   for seed in range(38900, 38964)])
                              for cell in CELLS])
            for cell, x in zip((*CELLS, ('all', 'all')), [*cells, cells.mean(0)], strict=True):
                stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
                for rule, row in zip(RULES, stats, strict=True):
                    writer.writerow([*pair, *cell, rule, *[f'{v:.10g}' for v in row]])
            out.flush()


if __name__ == '__main__':
    run(sys.stdout)
