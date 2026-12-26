"""Average two output gates formed from opposite halves of a single prefix."""
import csv
import sys

import numpy as np

from age_gate import prefixes
from blend_power import weights
from compressed_power import LENGTHS, compressed
from key_switch import path_gate, streams
from reuse_gate import designs
from switch_power import calibrate


def readouts(keys, denom, fitted):
    sq = np.clip((keys[:, 1:]*keys[:, :-1]).sum(-1)**2, 0., 1.)
    setups = dict(designs(keys))
    for design in ('own', 'halves'):
        variants = {}
        for d, same, other in setups[design]:
            base = path_gate(sq, d[:, None])
            move = calibrate(base, denom) - base
            variants.setdefault('none', []).append(base)
            variants.setdefault('pooled', []).append(base + fitted[0]*move)
            for mode, estimate in [('shared', same), ('cross', other)]:
                if design == 'own' and mode == 'cross':
                    continue
                rules = weights(estimate, fitted)
                for policy in ('split', 'smooth'):
                    label = mode + '_' + policy
                    variants.setdefault(label, []).append(base + rules[policy][:, None]*move)
        for label, pair in variants.items():
            yield (design, label), np.stack(pair)


def trial(dim, seed, fitted):
    rows = {}
    for old, new, keys in streams(dim, seed):
        if old == new:
            continue
        approx = dict(compressed(keys))
        for n, power, signal in prefixes(keys, LENGTHS):
            for key, pair in readouts(keys[:, 1:n+1], approx[n]['diagonal'], fitted):
                g = pair.mean(0)
                loss = 1 + power[:, 1:]*g*g - 2*signal[:, 1:]*g
                # Mean of the individual losses minus loss of the averaged gate.
                saving = power[:, 1:]*pair.var(axis=0)
                rows.setdefault(key, []).append([loss.mean(), saving.mean()])
    return {k: np.mean(v, axis=0) for k, v in rows.items()}


def run(out, source):
    row = next(r for r in csv.DictReader(source) if r['method'] == 'diagonal')
    fitted = tuple(float(row[k]) for k in ('pooled', 'low', 'high'))
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'design', 'policy', 'risk', 'saving', 'vs_none', 'none_se',
                     'vs_pooled', 'pooled_se', 'vs_split', 'split_se',
                     'vs_same_design_none', 'same_design_none_se',
                     'vs_shared', 'shared_se'])
    for dim in (5, 10, 15):
        trials = [trial(dim, s, fitted) for s in range(30350, 30414)]
        for key in trials[0]:
            x = np.array([t[key] for t in trials])
            stats = list(x.mean(0))
            design, policy = key
            for ref in [('own', 'none'), ('own', 'pooled'), ('own', 'shared_split'),
                        (design, 'none'), (design, policy.replace('cross_', 'shared_'))]:
                diff = x[:, 0] - [t[ref][0] for t in trials]
                stats.extend((diff.mean(), diff.std(ddof=1)/np.sqrt(len(diff))))
            writer.writerow([dim, *key, *[f'{v:.10g}' for v in stats]])


if __name__ == '__main__':
    with open('blend_weights.csv') as source:
        run(sys.stdout, source)
