"""Compare dimension-based gain assignment with all permutations in expectation."""
import csv
import sys

import numpy as np

from lag_gain import (BEFORE, CELLS, RULES, eligibility, perturb,
                      read_selection, shift_keys, tangent_samples, trace_keys)


def contrast(low, allowed, a, b):
    # Uniform permutations of the assigned gains among eligible sequences only.
    w = (low & allowed).sum()/max(1, allowed.sum())
    assigned = (allowed*np.where(low, a, b)).mean()
    shuffled = (allowed*(w*a+(1-w)*b)).mean()
    return assigned, shuffled, assigned-shuffled, float(0 < w < 1)


def trial(old, new, rho, noise, seed, rule, batch=16):
    cut, low, high = rule
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)
    samples = tangent_samples(keys[:, 1:])
    rows = []
    trace = trace_keys(keys, old, new, 12, extra_gains=(low, high))
    for n, (active, _, effects) in enumerate(trace, BEFORE+1):
        d, _, allowed = eligibility(samples[:, :n-2], active)
        rows.append(contrast(d < cut, allowed, *effects))
    return np.mean(rows, axis=0)


def run(out, selection):
    rule = RULES[read_selection(selection)['joint']]
    writer = csv.writer(out, lineterminator='\n')
    fields = ['assigned_vs_full', 'shuffled_vs_full', 'difference', 'mixed_rate']
    writer.writerow(['old', 'new', 'rho', 'noise', 'cut', 'low', 'high',
                     *fields, *[k+'_se' for k in fields]])
    for pair in ((5, 5), (5, 10), (6, 8)):
        cells = np.array([[trial(*pair, *cell, seed, rule) for seed in range(38300, 38332)]
                          for cell in CELLS])
        for cell, x in zip((*CELLS, ('all', 'all')), [*cells, cells.mean(0)], strict=True):
            stats = [*x.mean(0), *(x.std(0, ddof=1)/np.sqrt(len(x)))]
            writer.writerow([*pair, *cell, *rule, *[f'{v:.10g}' for v in stats]])


if __name__ == '__main__':
    run(sys.stdout, sys.stdin)
