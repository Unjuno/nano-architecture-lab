"""Hold rank fixed while varying overlap in independent adjacent key pairs."""
import argparse
import csv
import sys

import numpy as np

from age_gate import age_gate, prefixes

LENGTHS = (8, 16, 32, 64)


def streams(dim, seed, batch=64):
    rng = np.random.default_rng([seed, dim])
    basis, _ = np.linalg.qr(rng.normal(size=(batch, 16, dim+1)))
    z = rng.normal(size=(batch, max(LENGTHS), dim))
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    a, b = z[:, ::2], z[:, 1::2]
    perp = b - (a*b).sum(-1, keepdims=True)*a
    perp /= np.linalg.norm(perp, axis=-1, keepdims=True)
    for rho in (None, .5, .8, .95):
        coords = z.copy()
        if rho is not None:
            coords[:, 1::2] = rho*a + np.sqrt(1-rho**2)*perp
        keys = np.concatenate([basis[:, :, :1].transpose(0, 2, 1),
                               coords @ basis[:, :, 1:].transpose(0, 2, 1)], axis=1)
        yield rho, keys


def estimate(keys, lag, start=None):
    """Prefix-only estimate using the same four-pair prior as experiment 11."""
    start = lag if start is None else start
    left, right = keys[:, start-lag:keys.shape[1]-lag], keys[:, start:]
    squared = np.einsum('btd,btd->bt', left, right)**2
    return np.clip((4 + squared.shape[1]) / (4/15 + squared.sum(1)), 2, 15)


def local_gate(keys, dim, gate):
    """Correct for retention through the immediately following write."""
    overlap = np.einsum('btd,btd->bt', keys[:, :-1], keys[:, 1:])
    factor = (1 - overlap**2) / (1 - 1 / dim[:, None])
    adjusted = gate.copy()
    adjusted[:, :-1] = np.clip(gate[:, :-1] * factor, 0., 1.)
    return adjusted


def trial(dim, seed):
    result = {}
    for rho, keys in streams(dim, seed):
        for length, power, signal in prefixes(keys, LENGTHS):
            later = keys[:, 1:length+1]
            age = np.arange(length)[::-1]
            adjacent = estimate(later, 1)
            distant = estimate(later, 2)
            for name, d in [('known', np.full(len(keys), dim)),
                            ('adjacent', adjacent), ('trimmed', estimate(later, 1, 2)),
                            ('lag2', distant), ('local', distant), ('shift', distant)]:
                gate = age_gate(age, d[:, None])
                if name in ('local', 'shift'):
                    gate = local_gate(later, d, gate)
                    if name == 'shift':
                        # Preserve the gain distribution and newest read exactly.
                        gate[:, :-1] = np.roll(gate[:, :-1], 1, axis=1)
                risk = 1 + gate**2 * power[:, 1:] - 2*gate*signal[:, 1:]
                result[rho, length, name] = [d.mean(), gate.mean(), risk.mean(),
                                            risk[:, ::2].mean(), risk[:, 1::2].mean()]
    return result


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'rho', 'length', 'method', 'estimated_dim', 'mean_gate',
                     'risk', 'pair_first', 'pair_second', 'vs_adjacent', 'adjacent_se',
                     'vs_trimmed', 'trimmed_se', 'vs_known', 'known_se',
                     'vs_lag2', 'lag2_se', 'vs_shift', 'shift_se'])
    for dim in (15, 5):
        trials = [trial(dim, seed) for seed in seeds]
        for key in trials[0]:
            rho, length, method = key
            values = np.array([t[key] for t in trials])
            stats = list(values.mean(0))
            for ref in ('adjacent', 'trimmed', 'known', 'lag2', 'shift'):
                diff = values[:, 2] - [t[rho, length, ref][2] for t in trials]
                stats.extend((diff.mean(), diff.std(ddof=1)/np.sqrt(len(diff))))
            writer.writerow([dim, 'iid' if rho is None else rho, length, method,
                             *[f'{x:.9g}' for x in stats]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(28264, 28392) if args.holdout else range(28200, 28264))
