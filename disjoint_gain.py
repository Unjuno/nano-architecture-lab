"""Test whether short-branch confirmation survives non-overlapping key blocks."""
import argparse
import csv
import itertools
import sys

import numpy as np

from dimension_shift import BEFORE, shift_keys, trace_keys
from key_chain import tangent_samples
from persistent_gain import PAIRS
from rank_gain import perturb

RULES = ('full', 'union', 'single', 'lag1', 'lag6', 'lag12',
         'lag12_prior', 'halves', 'split_pairs')
FIELDS = ('extra', 'vs_none', 'vs_full', 'vs_union', 'margin80', 'vs_lag1')


def estimate(samples):
    return np.clip(1+(4+samples.shape[1])/(4/14+samples.sum(1)), 2, 15)


def confirm(samples):
    """Only triples wholly contained in a window may vote for that window."""
    full = estimate(samples)
    current = samples[:, -10:]
    yes = estimate(current) > full
    pairs = [yes & (estimate(samples[:, -10-lag:-lag]) > full) for lag in (1, 6, 12)]
    prior = yes & (estimate(samples[:, -22:-12]) > estimate(samples[:, :-12]))
    halves = (estimate(current[:, :4]) > full) & (estimate(current[:, -4:]) > full)
    split = (estimate(current[:, ::2]) > full) & (estimate(current[:, 1::2]) > full)
    return np.stack([np.zeros_like(yes), np.ones_like(yes), yes, *pairs, prior, halves, split])


def trial(old, new, rho, noise, seed, batch=16):
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)
    samples = tangent_samples(keys[:, 1:])
    rows = []
    for n, (_, active, _, change) in enumerate(trace_keys(keys, old, new, 12), BEFORE+1):
        allowed = confirm(samples[:, :n-2])
        extra = allowed & (active[2] & ~active[0])
        risk = ((active[0] | extra)*change.mean(1)).mean(1)
        rows.append(np.column_stack([extra.mean(1), risk, risk-risk[0], risk-risk[1],
                                     risk-risk[0]-.8*(risk[1]-risk[0]),
                                     risk-risk[RULES.index('lag1')]]))
    return np.mean(rows, axis=0)


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['old', 'new', 'rho', 'noise', 'rule', *FIELDS,
                     *[f+'_se' for f in FIELDS]])
    for old, new in PAIRS:
        cells = []
        for rho, noise in itertools.product((.91, .93), (0., .1)):
            x = np.array([trial(old, new, rho, noise, seed) for seed in seeds])
            cells.append((rho, noise, x))
        avg = np.mean([x for _, _, x in cells], axis=0)
        for rho, noise, x in [*cells, ('all', 'all', avg)]:
            stats = np.hstack((x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))))
            for name, row in zip(RULES, stats, strict=True):
                writer.writerow([old, new, rho, noise, name, *[f'{v:.10g}' for v in row]])
        out.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(37700, 37732) if args.holdout else range(37600, 37616))
