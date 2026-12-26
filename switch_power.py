"""Can an auxiliary state tracking output power improve correlation-aware gates?"""
import csv
import sys

import numpy as np

from age_gate import prefixes
from key_switch import BEFORE, OFFSETS, gates, streams


def powers(keys, lengths, sigma=.03):
    """Track C = M M^T for unit keys and full writes, independent of value width."""
    batch, _, dim = keys.shape
    state = np.zeros((batch, dim, dim))
    for i, key in enumerate(keys.transpose(1, 0, 2)):
        v = np.einsum('bij,bj->bi', state, key)
        outer = key[:, :, None] * v[:, None, :]
        kk = key[:, :, None] * key[:, None, :]
        state += (1 + (key*v).sum(1))[:, None, None] * kk - outer - outer.transpose(0, 2, 1)
        if i in lengths:
            queries = keys[:, 1:i+1]
            yield i, ((queries @ state) * queries).sum(-1) + sigma**2


def calibrate(gate, power):
    scaled = np.clip(gate / power, 0., 1.)
    scaled[:, -1] = 1.
    return scaled


def trial(dim, seed):
    results = {}
    lengths = [BEFORE + i for i in OFFSETS]
    for old, new, keys in streams(dim, seed):
        if old == new:
            continue
        tracked = dict(powers(keys, lengths))
        for length, power, signal in prefixes(keys, lengths):
            for name, g in gates(keys[:, 1:length+1]).items():
                if name not in ('immediate', 'path'):
                    continue
                scaled = calibrate(g, tracked[length])
                def risk(x):
                    return 1 + x*x*power[:, 1:] - 2*x*signal[:, 1:]
                raw, adjusted = risk(g), risk(scaled)
                delta = adjusted - raw
                results[old, new, length-BEFORE, name] = [
                    raw.mean(), adjusted.mean(), delta.mean(),
                    delta[:, :BEFORE].mean(), delta[:, BEFORE:].mean()]
    return results


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'old', 'new', 'offset', 'gate', 'base', 'adjusted',
                     'delta', 'before_delta', 'after_delta', 'delta_se',
                     'before_se', 'after_se'])
    for dim in (15, 5):
        trials = [trial(dim, seed) for seed in range(29100, 29164)]
        for key in trials[0]:
            x = np.array([t[key] for t in trials])
            stats = [*x.mean(0), *(x[:, 2:].std(0, ddof=1)/np.sqrt(len(x)))]
            writer.writerow([dim, *key, *[f'{v:.9g}' for v in stats]])


if __name__ == '__main__':
    run(sys.stdout)
