"""Does forgetting old key directions help after a subspace change?"""
import argparse
import csv
import sys

import numpy as np

from adaptive_gain import GAIN, dimensions
from age_gate import prefixes
from compressed_power import LENGTHS
from key_switch import BEFORE, path_gate, streams

HALVES = (0, 16, 8, 4)  # zero denotes no decay
FIELDS = ('active', 'risk', 'vs_none', 'vs_full', 'vs_fixed', 'old', 'new',
          'harmful', 'margin')


def rotate(keys, dim, count):
    """For aligned streams, swap tangent axes with unused axes after the boundary."""
    if not 0 <= count <= min(dim-1, 15-dim):
        raise ValueError('insufficient tangent or unused directions')
    if count == 0:
        return keys
    out = keys.copy()
    tail = out[:, BEFORE+1:]
    # Householder reflection sends the boundary vector to +/- e1.
    v = keys[:, BEFORE:BEFORE+1].copy()
    v[:, :, 1] += np.where(v[:, :, 1] >= 0, 1., -1.)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    tail -= 2*(tail*v).sum(-1, keepdims=True)*v
    left = slice(dim-count+1, dim+1)
    right = slice(dim+1, dim+count+1)
    tail[:, :, left], tail[:, :, right] = tail[:, :, right].copy(), tail[:, :, left].copy()
    tail -= 2*(tail*v).sum(-1, keepdims=True)*v
    return out


def detectors(keys, lengths=LENGTHS, halves=HALVES):
    decay = np.array([2**(-1/h) if h else 1. for h in halves])
    mass = np.zeros(len(halves))
    batch, _, width = keys.shape
    scatter = np.zeros((len(halves), batch, width, width))
    for n, k in enumerate(keys.transpose(1, 0, 2), 1):
        mass = mass*decay + 1
        scatter *= decay[:, None, None, None]
        scatter += k[:, :, None]*k[:, None, :]
        if n in lengths:
            yield n, np.linalg.eigvalsh(scatter)[..., -14]/mass[:, None]


def effects(k, p, s, levels, dim):
    return score_active(k, p, s, levels >= .03**2, dim)


def score_active(k, p, s, active, dim):
    after, _ = dimensions(k)
    sq = np.clip((k[:, 1:]*k[:, :-1]).sum(-1)**2, 0., 1.)
    g = path_gate(sq, after)
    up = np.minimum(1., g*GAIN)
    base = (1+p*g*g-2*s*g).mean()
    change = (up-g)*(p*(up+g)-2*s)
    fixed = change.mean(1)
    delta = active*fixed
    limit = .8*fixed if dim == 15 else .0001
    old = active*change[:, :BEFORE].mean(1)
    new = active*change[:, BEFORE:].mean(1)
    return np.stack([active, base+delta, delta, delta-delta[0], delta-fixed, old,
                     new, delta > 0, delta-limit], axis=-1).mean(1)


def trial(dim, seed, batch=32, *, detector=detectors, control=True):
    rows = {}
    for a, b, keys in streams(dim, seed, batch, aligned=True):
        if a == b:
            continue
        for count in (sorted({0, 15-dim}) if control else [15-dim]):
            data = rotate(keys, dim, count)
            traces = detector(data[:, 1:])
            for (n, p, s), (m, levels) in zip(prefixes(data, LENGTHS), traces, strict=True):
                assert n == m
                values = effects(data[:, 1:n+1], p[:, 1:], s[:, 1:], levels, dim)
                for offset in ('all', n-BEFORE):
                    rows.setdefault((count, offset), []).append(values)
    return {key: np.mean(v, axis=0) for key, v in rows.items()}


def run(out, seeds, detector=detectors, settings=HALVES, label="half_life", control=True):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'swapped', 'offset', label, *FIELDS,
                     *[f+'_se' for f in FIELDS]])
    for dim in (15, 12, 10):
        trials = [trial(dim, seed, detector=detector, control=control) for seed in seeds]
        for key in trials[0]:
            x = np.array([t[key] for t in trials])
            stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=1)
            for setting, row in zip(settings, stats, strict=True):
                writer.writerow([dim, *key, setting, *[f'{v:.10g}' for v in row]])
        out.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(32500, 32532) if args.holdout else range(32400, 32416))
