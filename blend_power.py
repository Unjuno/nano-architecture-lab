"""Fit calibration strength on separate streams, then evaluate frozen weights."""
import argparse
import csv
import sys

import numpy as np

from age_gate import prefixes
from compressed_power import LENGTHS, compressed
from key_chain import tangent
from key_switch import BEFORE, path_gate, streams
from moment_power import predicted_power
from switch_power import calibrate

TRAIN = range(29700, 29732)
TEST = range(29800, 29864)
METHODS = ('scalar', 'diagonal', 'moment', 'full')


def coefficients(g, adjusted, power, signal):
    """Per-sequence loss for g + w * (adjusted - g) is C + B*w + A*w^2."""
    delta = adjusted - g
    return np.column_stack(((1 + power*g*g - 2*g*signal).mean(1),
                            (2*delta*(power*g - signal)).mean(1),
                            (power*delta**2).mean(1)))


def examples(dim, seed):
    for old, new, keys in streams(dim, seed):
        if old == new:
            continue
        approximations = dict(compressed(keys))
        for n, power, signal in prefixes(keys, LENGTHS):
            later = keys[:, 1:n+1]
            d = tangent(later)
            sq = np.clip((later[:, 1:]*later[:, :-1]).sum(-1)**2, 0., 1.)
            base = path_gate(sq, d[:, None])
            estimates = {**approximations[n], 'moment': predicted_power(sq, d),
                         'full': power[:, 1:]}
            for method, p in estimates.items():
                terms = coefficients(base, calibrate(base, p), power[:, 1:], signal[:, 1:])
                yield (old, new, n-BEFORE, method), d, terms


def optimum(terms):
    _, b, a = terms
    return np.clip(-b/(2*a), 0., 1.) if a > 0 else 0.


def fit(out):
    totals = {name: np.zeros((2, 3)) for name in METHODS}
    for dim in (5, 15):
        for seed in TRAIN:
            for key, d, terms in examples(dim, seed):
                for i, mask in enumerate((d < 10, d >= 10)):
                    totals[key[-1]][i] += terms[mask].sum(0)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['method', 'pooled', 'low', 'high'])
    for name, groups in totals.items():
        writer.writerow([name, optimum(groups.sum(0)), *map(optimum, groups)])


def weights(d, fitted):
    pooled, low, high = fitted
    return {'none': 0., 'unmixed': 1., 'pooled': pooled,
            'split': np.where(d < 10, low, high),
            'smooth': low + (high-low)*np.clip((d-5)/10, 0., 1.)}


def evaluate(dim, seed, models):
    scores = {}
    for key, d, terms in examples(dim, seed):
        c, b, a = terms.T
        for policy, w in weights(d, models[key[-1]]).items():
            scores[(*key, policy)] = np.mean(c + w*(b + a*w))
    return scores


def validate(out, source):
    models = {r['method']: tuple(float(r[k]) for k in ('pooled', 'low', 'high'))
              for r in csv.DictReader(source)}
    writer = csv.writer(out, lineterminator='\n')
    refs = ('none', 'unmixed', 'pooled')
    writer.writerow(['dim', 'old', 'new', 'offset', 'method', 'policy', 'risk',
                     *[s for ref in refs for s in ('vs_' + ref, ref + '_se')]])
    for dim in (5, 10, 15):
        trials = [evaluate(dim, seed, models) for seed in TEST]
        data = {key: np.array([t[key] for t in trials]) for key in trials[0]}
        # Average correlated read times and shift directions within each seed first.
        for method in METHODS:
            for policy in weights(np.array([10]), models[method]):
                rows = [v for k, v in data.items() if k[-2:] == (method, policy)]
                data['all', 'all', 'all', method, policy] = np.mean(rows, axis=0)
        for key, scores in data.items():
            stats = [scores.mean()]
            for ref in refs:
                diff = scores - data[key[:-1] + (ref,)]
                stats.extend((diff.mean(), diff.std(ddof=1) / np.sqrt(len(scores))))
            writer.writerow([dim, *key, *[f'{s:.10g}' for s in stats]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=argparse.FileType('r'))
    args = parser.parse_args()
    if args.weights:
        validate(sys.stdout, args.weights)
    else:
        fit(sys.stdout)
