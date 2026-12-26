"""Separate dimension-dependent amplification from changes in path decay."""
import argparse
import csv
import sys

import numpy as np

from age_gate import prefixes
from cap_order import variants
from compressed_power import LENGTHS
from key_chain import tangent_samples
from key_switch import path_gate, streams
from partition_gate import estimates, groups

GAIN = 1.158130202  # Experiment 20, frozen before testing.
FIELDS = ('gain', 'risk', 'vs_none', 'vs_after_none', 'vs_fixed', 'vs_rolled',
          'selection', 'curvature', 'margin')


def dimensions(keys):
    samples = tangent_samples(keys)
    idx = groups(samples.shape[1], 8, 'blocks')
    after = variants(estimates(samples, idx, .5, upper=None))['after']
    pooled = estimates(samples, [np.arange(samples.shape[1])], 4)
    return after, pooled


def multipliers(after, pooled):
    def ramp(d):
        return 1 + (GAIN-1)*np.clip((d-10)/5, 0, 1)

    return {'none': np.ones_like(after), 'fixed': np.full_like(after, GAIN),
            'reuse': ramp(after), 'adaptive': ramp(pooled),
            'rolled': np.roll(ramp(pooled), 1, axis=0)}


def coefficients(g, p, s):
    # The latest write stays at one. For older writes a*g never exceeds one.
    linear = 2*g*(p*g-s)
    quadratic = p*g*g
    return ((1 + quadratic - 2*s*g).mean(),
            linear[:, :-1].sum(1, keepdims=True)/g.shape[1],
            quadratic[:, :-1].sum(1, keepdims=True)/g.shape[1])


def evaluate(keys, p, s, dim):
    after, pooled = dimensions(keys)
    sq = np.clip((keys[:, 1:]*keys[:, :-1]).sum(-1)**2, 0., 1.)
    shifts = {name: a-1 for name, a in multipliers(after, pooled).items()}
    rows = {}
    for path, d in [('after', after), ('pooled', pooled)]:
        base, slope, curve = coefficients(path_gate(sq, d), p, s)
        terms = {name: ((x*slope).mean(), (x*x*curve).mean())
                 for name, x in shifts.items()}
        effects = {name: sum(pair) for name, pair in terms.items()}
        if path == 'after':
            reference = base
            limit = .8*effects['fixed'] if dim == 15 else .0001
        for name, change in effects.items():
            risk = base + change
            first, second = np.subtract(terms[name], terms['rolled'])
            rows[path, name] = [1+shifts[name].mean(), risk, change, risk-reference,
                                change-effects['fixed'], change-effects['rolled'],
                                first, second, risk-reference-limit]
    return rows


def trial(dim, seed):
    rows = {}
    for old, new, keys in streams(dim, seed):
        if old == new:
            continue
        for n, p, s in prefixes(keys, LENGTHS):
            scores = evaluate(keys[:, 1:n+1], p[:, 1:], s[:, 1:], dim)
            for key, row in scores.items():
                rows.setdefault(key, []).append(row)
    return {k: np.mean(v, axis=0) for k, v in rows.items()}


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'path', 'method', *FIELDS, *[k+'_se' for k in FIELDS]])
    for dim in (15, 12, 10, 5):
        trials = [trial(dim, seed) for seed in seeds]
        for key in trials[0]:
            x = np.array([t[key] for t in trials])
            stats = [*x.mean(0), *(x.std(0, ddof=1)/np.sqrt(len(x)))]
            writer.writerow([dim, *key, *[f'{v:.10g}' for v in stats]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(31600, 31664) if args.holdout else range(31500, 31532))
