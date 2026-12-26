"""Ablate upper clipping before and after averaging dimension estimates."""
import argparse
import csv
import sys

import numpy as np

from age_gate import prefixes
from compressed_power import LENGTHS
from key_chain import tangent_samples
from key_switch import path_gate, streams
from partition_gate import estimates, groups

FIELDS = ('estimate', 'mae', 'above15', 'risk', 'vs_base', 'vs_pooled',
          'vs_before', 'vs_matched_cap', 'linear', 'quadratic')


def variants(raw):
    mean = raw.mean(1, keepdims=True)
    return {'before': np.minimum(raw, 15).mean(1, keepdims=True),
            'after': np.minimum(mean, 15), 'uncapped': mean}


def evaluate(keys, power, signal, dim):
    samples = tangent_samples(keys)
    sq = np.clip((keys[:, 1:]*keys[:, :-1]).sum(-1)**2, 0., 1.)
    all_idx = [np.arange(samples.shape[1])]

    def risk(g):
        return (1 + power*g*g - 2*signal*g).mean()

    base = risk(path_gate(sq, estimates(samples, all_idx, 4)))
    for count in (2, 4, 8):
        idx = groups(samples.shape[1], count, 'blocks')
        for prior in (4./count, 4.):
            pooled = estimates(samples, all_idx, count*prior, upper=None)
            capped_risk = risk(path_gate(sq, np.minimum(pooled, 15)))
            raw = estimates(samples, idx, prior, upper=None)
            dims = variants(raw)
            before = path_gate(sq, dims['before'])
            for mode, d in dims.items():
                g = path_gate(sq, d)
                error = risk(g)
                matched = risk(path_gate(sq, pooled)) if mode == 'uncapped' else capped_risk
                move = g - before
                linear = (2*move*(power*before - signal)).mean()
                quadratic = (power*move**2).mean()
                yield (count, prior, mode), np.array([
                    d.mean(), np.abs(d-dim).mean(), (d > 15).mean(), error,
                    error-base, error-capped_risk, error-risk(before), error-matched,
                    linear, quadratic])


def trial(dim, seed):
    rows = {}
    for old, new, keys in streams(dim, seed):
        if old == new:
            continue
        for n, power, signal in prefixes(keys, LENGTHS):
            for key, values in evaluate(keys[:, 1:n+1], power[:, 1:], signal[:, 1:], dim):
                rows.setdefault(key, []).append(values)
    return {k: np.mean(v, axis=0) for k, v in rows.items()}


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'groups', 'prior_per_group', 'cap', *FIELDS,
                     *[m + '_se' for m in FIELDS]])
    for dim in (15, 12, 10, 5):
        trials = [trial(dim, s) for s in seeds]
        for key in trials[0]:
            x = np.array([t[key] for t in trials])
            stats = [*x.mean(0), *(x.std(0, ddof=1)/np.sqrt(len(x)))]
            writer.writerow([dim, *key, *[f'{v:.10g}' for v in stats]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(30832, 30896) if args.holdout else range(30800, 30832))
