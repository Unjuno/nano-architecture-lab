"""Require sustained evidence before enabling a recent-only amplification."""
import argparse
import csv
import itertools
import sys

import numpy as np

from dimension_shift import BEFORE, SHIFTS, shift_keys, trace_keys
from key_chain import tangent_samples
from rank_gain import perturb

PAIRS = (*SHIFTS, (5, 5), (6, 6), (8, 8), (10, 10))
RULES = tuple(itertools.product((0, 1, 2, 3), (1, 2, 4, 8)))
GAPS, RUNS = np.array(RULES).T[:, :, None]
FIELDS = ('extra', 'vs_none', 'vs_full', 'vs_union', 'margin80')


def evidence(keys, window=12):
    """Two causal sums over the same tangent samples as the readout."""
    samples = tangent_samples(keys)
    sums = np.pad(samples.cumsum(1), ((0, 0), (1, 0)))
    width = window-2
    for i in range(width, sums.shape[1]):
        full = np.clip(1+(4+i)/(4/14+sums[:, i]), 2, 15)
        recent = np.clip(1+(4+width)/(4/14+sums[:, i]-sums[:, i-width]), 2, 15)
        yield i+2, recent-full


def permits(keys):
    streak = np.zeros((len(RULES), len(keys)), dtype=int)
    for n, gap in evidence(keys):
        streak = np.where(gap > GAPS, np.minimum(streak+1, RUNS), 0)
        if n > BEFORE:
            yield streak >= RUNS


def trial(old, new, rho, noise, seed, batch=16):
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)
    decisions = trace_keys(keys, old, new, 12)
    rows = []
    for allowed, (_, active, _, change) in zip(permits(keys[:, 1:]), decisions, strict=True):
        full, recent = active[0], active[2]
        extra = (recent & ~full) & allowed
        masks = np.vstack((full, full | recent, full | extra))
        risk = (masks*change.mean(1)).mean(1)
        rows.append(np.column_stack([(masks & ~full).mean(1), risk, risk-risk[0],
                                     risk-risk[1], risk-risk[0]-.8*(risk[1]-risk[0])]))
    return np.mean(rows, axis=0)


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['old', 'new', 'rho', 'noise', 'gap', 'run', *FIELDS,
                     *[f+'_se' for f in FIELDS]])
    for old, new in PAIRS:
        cells = []
        for rho, noise in itertools.product((.91, .93), (0., .1)):
            x = np.array([trial(old, new, rho, noise, seed) for seed in seeds])
            cells.append((rho, noise, x))
        avg = np.mean([x for _, _, x in cells], axis=0)
        for rho, noise, x in [*cells, ('all', 'all', avg)]:
            stats = np.hstack((x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))))
            for key, row in zip((('full', 0), ('union', 0), *RULES), stats, strict=True):
                writer.writerow([old, new, rho, noise, *key, *[f'{v:.10g}' for v in row]])
        out.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(37300, 37332) if args.holdout else range(37200, 37216))
