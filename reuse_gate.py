"""Separate reuse of a dimension estimate from correlation with stored values."""
import argparse
import csv
import sys

import numpy as np

from age_gate import prefixes
from blend_power import coefficients, weights
from compressed_power import LENGTHS, compressed
from key_chain import tangent
from key_switch import path_gate, streams
from switch_power import calibrate

FIELDS = ('weight', 'base', 'risk', 'delta', 'selection', 'dispersion', 'vs_shared')


def designs(keys):
    """Each contrast holds the marginal estimate samples fixed in both roles."""
    d = tangent(keys)
    other = np.roll(d, 1)
    third = np.roll(d, 2)
    yield 'own', [(d, d, other)]
    yield 'donor', [(other, other, third)]
    half = keys.shape[1] // 2
    a, b = tangent(keys[:, :half]), tangent(keys[:, -half:])
    yield 'halves', [(a, a, b), (b, b, a)]


def summaries(terms, w):
    c, b, a = terms.T
    delta = np.mean(w*(b + w*a))
    shuffled = w.mean()*b.mean() + (w*w).mean()*a.mean()
    return np.array([w.mean(), c.mean(), c.mean()+delta, delta,
                     delta-shuffled, w.var()*a.mean()])


def contrast(keys, power, signal, denom, fitted):
    sq = np.clip((keys[:, 1:]*keys[:, :-1]).sum(-1)**2, 0., 1.)
    for design, pairs in designs(keys):
        scores = {}
        for read_dim, shared, separate in pairs:
            gate = path_gate(sq, read_dim[:, None])
            terms = coefficients(gate, calibrate(gate, denom), power, signal)
            for mode, d in [('shared', shared), ('separate', separate)]:
                rules = weights(d, fitted)
                for policy in ('split', 'smooth'):
                    scores.setdefault((mode, policy), []).append(summaries(terms, rules[policy]))
        for (mode, policy), samples in scores.items():
            row = np.mean(samples, axis=0)
            ref = np.mean(scores['shared', policy], axis=0)
            yield (design, mode, policy), np.r_[row, row[2]-ref[2]]


def trial(dim, seed, fitted):
    rows = {}
    for old, new, keys in streams(dim, seed):
        if old == new:
            continue
        approx = dict(compressed(keys))
        for n, power, signal in prefixes(keys, LENGTHS):
            for key, score in contrast(keys[:, 1:n+1], power[:, 1:], signal[:, 1:],
                                       approx[n]['diagonal'], fitted):
                rows.setdefault(key, []).append(score)
    return {k: np.mean(v, axis=0) for k, v in rows.items()}


def run(out, seeds, source):
    row = next(r for r in csv.DictReader(source) if r['method'] == 'diagonal')
    fitted = tuple(float(row[k]) for k in ('pooled', 'low', 'high'))
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'design', 'mode', 'policy', *FIELDS,
                     *[f + '_se' for f in FIELDS]])
    for dim in (5, 10, 15):
        samples = [trial(dim, seed, fitted) for seed in seeds]
        for key in samples[0]:
            x = np.array([s[key] for s in samples])
            stats = np.r_[x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))]
            writer.writerow([dim, *key, *[f'{v:.10g}' for v in stats]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    with open('blend_weights.csv') as source:
        run(sys.stdout, range(30164, 30228) if args.holdout else range(30100, 30164), source)
