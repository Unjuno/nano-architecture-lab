"""Compare averaging dimension estimates and outputs on matched tangent samples."""
import argparse
import csv
import sys

import numpy as np

from age_gate import prefixes
from compressed_power import LENGTHS
from key_chain import tangent_samples
from key_switch import path_gate, streams


def groups(size, count, layout):
    """Indices refer to triples, never to subsampled keys."""
    indices = np.arange(size)
    if layout == 'halves':
        half = (size+2)//2 - 2
        return [indices[:half], indices[-half:]]
    if layout == 'blocks':
        return np.array_split(indices, count)
    if layout == 'stride':
        return [indices[i::count] for i in range(count)]
    raise ValueError(layout)


def estimates(samples, indices, prior, upper=15):
    sizes = np.array([len(idx) for idx in indices])
    sums = np.stack([samples[:, idx].sum(1) for idx in indices], axis=1)
    return np.clip(1 + (prior+sizes) / (prior/14+sums), 2, upper)


def readouts(sq, dims):
    batch, count = dims.shape
    by_dim = path_gate(sq, dims.mean(1, keepdims=True))
    members = path_gate(np.repeat(sq, count, axis=0), dims.reshape(-1, 1))
    members = members.reshape(batch, count, -1)
    return by_dim, members.mean(1), members.var(1)


def evaluate(keys, power, signal):
    samples = tangent_samples(keys)
    sq = np.clip((keys[:, 1:]*keys[:, :-1]).sum(-1)**2, 0., 1.)
    def loss(g):
        return (1 + power*g*g - 2*signal*g).mean()
    base_dim = estimates(samples, [np.arange(samples.shape[1])], 4)
    base = loss(path_gate(sq, base_dim))
    designs = [('halves', 2, 4.)]
    designs.extend((layout, count, prior) for layout in ('blocks', 'stride')
                   for count in (2, 4, 8) for prior in (4., 4./count))
    for layout, count, prior in designs:
        idx = groups(samples.shape[1], count, layout)
        dims = estimates(samples, idx, prior)
        first, last, variance = readouts(sq, dims)
        a, b = loss(first), loss(last)
        saving = (power*variance).mean()
        yield (layout, count, prior), np.array([base, a, b, a-base, b-base, b-a,
                                                saving, b+saving-base, dims.mean()])


def trial(dim, seed):
    results = {}
    for old, new, keys in streams(dim, seed):
        if old == new:
            continue
        for n, power, signal in prefixes(keys, LENGTHS):
            for key, row in evaluate(keys[:, 1:n+1], power[:, 1:], signal[:, 1:]):
                results.setdefault(key, []).append(row)
    return {k: np.mean(v, axis=0) for k, v in results.items()}


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    metrics = ['base', 'dimension', 'output', 'dimension_delta', 'output_delta',
               'output_vs_dimension', 'saving', 'member_delta', 'mean_estimate']
    writer.writerow(['dim', 'layout', 'groups', 'prior_per_group', *metrics,
                     *[m+'_se' for m in metrics]])
    for dim in (5, 10, 15):
        trials = [trial(dim, s) for s in seeds]
        for key in trials[0]:
            x = np.array([t[key] for t in trials])
            stats = [*x.mean(0), *(x.std(0, ddof=1)/np.sqrt(len(x)))]
            writer.writerow([dim, *key, *[f'{v:.10g}' for v in stats]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(30532, 30596) if args.holdout else range(30500, 30532))
