"""Calibrate the recent-only branch after lag-six confirmation."""
import argparse
import csv
import itertools
import sys

import numpy as np

from dimension_shift import BEFORE, shift_keys, trace_keys
from disjoint_gain import estimate
from key_chain import tangent_samples
from persistent_gain import PAIRS
from rank_gain import perturb

LOW = (1., 1.05, 1.09, 1.11)
HIGH = (1.13, 1.16, 1.19)
GAINS = LOW + HIGH
RULES = tuple((0., g, g) for g in GAINS) + tuple(itertools.product((5.5, 6., 6.5), LOW, HIGH))
CUT, LO, HI = np.array([(c, GAINS.index(a), GAINS.index(b)) for c, a, b in RULES]).T
FIELDS = ('vs_none', 'vs_full', 'vs_union', 'margin80', 'vs_lag6', 'low_rate')
REF = RULES.index((0., 1.13, 1.13))
CELLS = tuple(itertools.product((.91, .93), (0., .1)))


def eligibility(samples, active):
    d = estimate(samples)
    confirm = (estimate(samples[:, -10:]) > d) & (estimate(samples[:, -16:-6]) > d)
    extra = active[2] & ~active[0]
    allowed = confirm & extra
    return d, extra, allowed


def score(samples, active, change, partial):
    d, extra, allowed = eligibility(samples, active)
    low = d < CUT[:, None]
    idx = np.where(low, LO[:, None], HI[:, None]).astype(int)
    effects = (partial[idx, np.arange(len(d))]*allowed).mean(1)
    base = (change*active[0]).mean()
    union = (change*extra).mean()
    ref = (change*allowed).mean()
    return np.column_stack([base+effects, effects, effects-union, effects-.8*union,
                            effects-ref, (low & allowed).mean(1)])


def trial(old, new, rho, noise, seed, batch=16):
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)
    samples = tangent_samples(keys[:, 1:])
    trace = trace_keys(keys, old, new, 12, extra_gains=GAINS)
    return np.mean([score(samples[:, :n-2], *row)
                    for n, row in enumerate(trace, BEFORE+1)], axis=0)


def margins(x):
    """Input shape: transitions, cells, rules, fields. Larger slack is better."""
    expansion = [i for i, (a, b) in enumerate(PAIRS) if a < b]
    gains = -x[expansion, :, :, FIELDS.index('margin80')].mean(1)
    safety = .0001-x[..., FIELDS.index('vs_none')].max((0, 1))
    return np.vstack((gains, safety))


def select(x):
    slack = margins(x).min(0)
    groups = {'uniform': [i for i, (c, _, _) in enumerate(RULES) if not c],
              'low_only': [i for i, (c, _, h) in enumerate(RULES) if c and h == 1.13],
              'joint': [i for i, (c, _, _) in enumerate(RULES) if c]}
    return {'reference': REF, **{k: max(indices, key=lambda i: slack[i])
                                 for k, indices in groups.items()}}


def read_selection(selection):
    chosen = {}
    for r in csv.DictReader(selection):
        if r['chosen']:
            for name in r['chosen'].split('|'):
                chosen[name] = RULES.index(tuple(float(r[k]) for k in ('cut', 'low', 'high')))
    if set(chosen) != {'reference', 'uniform', 'low_only', 'joint'}:
        raise ValueError('incomplete selection')
    return chosen


def run(out, seeds, selection=None):
    rows = []
    for old, new in PAIRS:
        cells = []
        for rho, noise in CELLS:
            x = np.array([trial(old, new, rho, noise, seed) for seed in seeds])
            cells.append(x)
        rows.append(np.array(cells))
    data = np.array(rows)
    if selection is None:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['cut', 'low', 'high', 'slack_5_10', 'slack_6_8', 'slack_safety', 'chosen'])
        means = data.mean(2)
        choices = select(means)
        for i, (rule, slack) in enumerate(zip(RULES, margins(means).T, strict=True)):
            names = '|'.join(k for k, idx in choices.items() if idx == i)
            writer.writerow([*rule, *slack, names])
        return
    chosen = read_selection(selection)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['old', 'new', 'rho', 'noise', 'policy', 'cut', 'low', 'high',
                     *FIELDS, *[k+'_se' for k in FIELDS]])
    for pair, block in zip(PAIRS, data):
        for cell, x in zip((*CELLS, ('all', 'all')), [*block, block.mean(0)]):
            for name, idx in chosen.items():
                y = x[:, idx]
                stats = [*y.mean(0), *(y.std(0, ddof=1)/np.sqrt(len(y)))]
                writer.writerow([*pair, *cell, name, *RULES[idx], *[f'{v:.10g}' for v in stats]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--selection', type=argparse.FileType('r'))
    args = parser.parse_args()
    run(sys.stdout, range(38100, 38132) if args.selection else range(38000, 38016),
        args.selection)
