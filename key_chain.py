"""Separate dimension estimation from readout under persistent key correlations."""
import argparse
import csv
import sys

import numpy as np

from age_gate import age_gate, prefixes
from key_pairs import estimate, local_gate

LENGTHS = (16, 32, 64)


def streams(dim, seed, batch=64):
    rng = np.random.default_rng([seed, dim])
    basis, _ = np.linalg.qr(rng.normal(size=(batch, 16, dim + 1)))
    noise = rng.normal(size=(batch, max(LENGTHS), dim))
    noise /= np.linalg.norm(noise, axis=2, keepdims=True)
    for rho in (None, .5, .8, .95):
        z = noise.copy()
        if rho is not None:
            for i in range(1, z.shape[1]):
                prev = z[:, i-1]
                v = noise[:, i] - (noise[:, i]*prev).sum(1, keepdims=True)*prev
                v /= np.linalg.norm(v, axis=1, keepdims=True)
                z[:, i] = rho*prev + np.sqrt(1-rho**2)*v
        yield rho, np.concatenate((basis[:, :, :1].transpose(0, 2, 1),
                                   z @ basis[:, :, 1:].transpose(0, 2, 1)), axis=1)


def overlap(dim, rho, lag):
    """Expected squared inner product at a positive lag."""
    if rho is None:
        return 1 / dim
    return 1/dim + (1-1/dim) * ((dim*rho**2-1)/(dim-1))**lag


def tangent_samples(keys):
    """Compare the two neighbors after projecting off their common middle key."""
    middle = keys[:, 1:-1]
    def residual(x):
        y = x - (x*middle).sum(-1, keepdims=True)*middle
        norm = np.linalg.norm(y, axis=-1, keepdims=True)
        if np.any(norm < 1e-12):
            raise ValueError('collinear neighbors have no tangent direction')
        return y / norm
    dots = (residual(keys[:, :-2])*residual(keys[:, 2:])).sum(-1)
    return dots**2


def tangent(keys):
    samples = tangent_samples(keys)
    return np.clip(1 + (4 + samples.shape[1]) / (4/14 + samples.sum(1)), 2, 15)


def retention(age, dim, squared):
    """Mean target coefficient after age writes in the constant-overlap chain."""
    decay = 1 - (1-squared)/(dim-1)
    return np.where(age == 0, 1., (1-squared)*decay**np.maximum(0, age-1))


def trial(dim, seed):
    result = {}
    for rho, keys in streams(dim, seed):
        for length, power, signal in prefixes(keys, LENGTHS):
            later = keys[:, 1:length+1]
            age = np.arange(length)[::-1]
            squared = ((later[:, 1:]*later[:, :-1]).sum(-1)**2).mean(1, keepdims=True)
            estimates = {f'lag{k}': estimate(later, k) for k in (1, 2, 4, 8)}
            estimates['tangent'] = tangent(later)
            estimates['known'] = np.full(len(keys), dim)
            for name, d in estimates.items():
                gate = age_gate(age, d[:, None])
                gates = {'age': gate, 'local': local_gate(later, d, gate),
                         'signal': retention(age, d[:, None], squared)}
                for method, g in gates.items():
                    risk = 1 + g**2 * power[:, 1:] - 2*g*signal[:, 1:]
                    result[rho, length, name, method] = [
                        d.mean(), np.abs(d-dim).mean(), g.mean(), risk.mean(),
                        risk[:, :length//2].mean(), risk[:, length//2:].mean()]
    return result


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'rho', 'length', 'estimate', 'gate', 'mean_dim', 'mae',
                     'mean_gate', 'risk', 'older', 'newer',
                     'vs_age', 'age_se', 'vs_local', 'local_se', 'vs_lag2', 'lag2_se'])
    for dim in (15, 5):
        trials = [trial(dim, seed) for seed in seeds]
        for key in trials[0]:
            rho, length, name, method = key
            data = np.array([t[key] for t in trials])
            stats = list(data.mean(0))
            for ref in ((name, 'age'), (name, 'local'), ('lag2', method)):
                diff = data[:, 3] - [t[(rho, length) + ref][3] for t in trials]
                stats.extend((diff.mean(), diff.std(ddof=1)/np.sqrt(len(diff))))
            writer.writerow([dim, 'iid' if rho is None else rho, length, name, method,
                             *[f'{x:.9g}' for x in stats]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(28564, 28692) if args.holdout else range(28500, 28564))
