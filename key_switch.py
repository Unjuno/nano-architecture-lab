"""Readout after a change of adjacent-key correlation, without a change label."""
import argparse
import csv
import sys

import numpy as np

from age_gate import prefixes
from key_chain import retention, tangent

BEFORE = 24
OFFSETS = (1, 2, 4, 8, 16, 24)
SHIFTS = ((.5, .95), (.95, .5), (.5, .5), (.95, .95))


def streams(dim, seed, batch=64, *, aligned=False, switch=BEFORE, shifts=SHIFTS, schedule=None):
    rng = np.random.default_rng([seed, dim])
    basis, _ = np.linalg.qr(rng.normal(size=(batch, 16, dim+1)))
    if aligned:
        # Keep the same random draws for the latent chain in either frame.
        basis = np.broadcast_to(np.eye(16, dim+1), basis.shape)
    noise = rng.normal(size=(batch, BEFORE + max(OFFSETS), dim))
    noise /= np.linalg.norm(noise, axis=-1, keepdims=True)
    if schedule is not None:
        if schedule.shape != (batch, noise.shape[1]-1) or not np.all(np.abs(schedule) < 1):
            raise ValueError('expected one correlation in (-1,1) per adjacent pair')
        shifts = ((None, None),)
    for old, new in shifts:
        z = noise.copy()
        for i in range(1, z.shape[1]):
            rho = (old if i < switch else new) if schedule is None else schedule[:, i-1:i]
            prev = z[:, i-1]
            v = noise[:, i] - (noise[:, i]*prev).sum(1, keepdims=True)*prev
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            z[:, i] = rho*prev + np.sqrt(1-rho**2)*v
        yield old, new, np.concatenate((basis[:, :, :1].transpose(0, 2, 1),
                                        z @ basis[:, :, 1:].transpose(0, 2, 1)), axis=1)


def path_gate(squared, dim, global_decay=False):
    """Keep the immediate projection separate from all later decay factors."""
    factors = squared
    if global_decay:
        factors = np.broadcast_to(squared.mean(1, keepdims=True), squared.shape)
    decay = 1 - (1-factors)/(dim-1)
    suffix = np.cumprod(decay[:, ::-1], axis=1)[:, ::-1]
    ones = np.ones((len(squared), 1))
    older = (1-squared) * np.hstack((suffix[:, 1:], ones))
    return np.hstack((older, ones))


def gates(keys):
    dim = tangent(keys)[:, None]
    squared = np.clip((keys[:, 1:]*keys[:, :-1]).sum(-1)**2, 0., 1.)
    age = np.arange(keys.shape[1])[::-1]
    return {
        'history': retention(age, dim, squared.mean(1, keepdims=True)),
        'recent4': retention(age, dim, squared[:, -4:].mean(1, keepdims=True)),
        'immediate': path_gate(squared, dim, global_decay=True),
        'path': path_gate(squared, dim),
    }


def trial(dim, seed):
    result = {}
    lengths = [BEFORE + i for i in OFFSETS]
    for old, new, keys in streams(dim, seed):
        for length, power, signal in prefixes(keys, lengths):
            for name, gate in gates(keys[:, 1:length+1]).items():
                error = 1 + gate**2 * power[:, 1:] - 2*gate*signal[:, 1:]
                result[old, new, length-BEFORE, name] = [
                    error.mean(), error[:, :BEFORE].mean(), error[:, BEFORE:].mean(),
                    error[:, BEFORE-1].mean()]
    return result


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    metrics = ('mean', 'before', 'after', 'boundary')
    writer.writerow(['dim', 'old', 'new', 'offset', 'method', *metrics,
                     *[m + suffix for m in metrics for suffix in ('_vs_history', '_se')],
                     'vs_recent4', 'recent4_se', 'vs_immediate', 'immediate_se'])
    for dim in (15, 5):
        trials = [trial(dim, seed) for seed in seeds]
        data = {key: np.array([t[key] for t in trials]) for key in trials[0]}
        for key, values in data.items():
            diff = values - data[key[:-1] + ('history',)]
            paired = np.column_stack((diff.mean(0), diff.std(0, ddof=1)/np.sqrt(len(diff))))
            stats = [*values.mean(0), *paired.ravel()]
            for ref in ('recent4', 'immediate'):
                change = values[:, 0] - data[key[:-1] + (ref,)][:, 0]
                stats.extend((change.mean(), change.std(ddof=1)/np.sqrt(len(change))))
            writer.writerow([dim, *key, *[f'{x:.9g}' for x in stats]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(28964, 29092) if args.holdout else range(28900, 28964))
