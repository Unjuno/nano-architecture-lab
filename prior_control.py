"""Compare partitioning to one estimate with the same total prior weight."""
import csv
import sys

import numpy as np

from age_gate import prefixes
from compressed_power import LENGTHS
from key_chain import tangent_samples
from key_switch import path_gate, streams
from partition_gate import estimates, groups, readouts


def compare(keys, power, signal):
    samples = tangent_samples(keys)
    sq = np.clip((keys[:, 1:]*keys[:, :-1]).sum(-1)**2, 0., 1.)
    all_idx = [np.arange(samples.shape[1])]
    def risk(gate):
        return (1 + gate**2 * power - 2*gate*signal).mean()
    base = risk(path_gate(sq, estimates(samples, all_idx, 4)))
    for count in (2, 4, 8):
        pooled = risk(path_gate(sq, estimates(samples, all_idx, 4*count)))
        dims = estimates(samples, groups(samples.shape[1], count, 'blocks'), 4)
        first, last, _ = readouts(sq, dims)
        a, b = risk(first), risk(last)
        yield count, np.array([base, pooled, a, b, pooled-base, a-pooled, b-pooled])


def trial(dim, seed):
    rows = {}
    for old, new, keys in streams(dim, seed):
        if old == new:
            continue
        for n, power, signal in prefixes(keys, LENGTHS):
            for count, result in compare(keys[:, 1:n+1], power[:, 1:], signal[:, 1:]):
                rows.setdefault(count, []).append(result)
    return {k: np.mean(v, axis=0) for k, v in rows.items()}


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'groups', 'base', 'pooled', 'dimension', 'output',
                     'pooled_vs_base', 'dimension_vs_pooled', 'output_vs_pooled',
                     'pooled_vs_base_se', 'dimension_vs_pooled_se', 'output_vs_pooled_se'])
    for dim in (5, 8, 10, 12, 15):
        rows = [trial(dim, seed) for seed in range(30700, 30732)]
        for count in rows[0]:
            data = np.array([r[count] for r in rows])
            stats = [*data.mean(0), *(data[:, -3:].std(0, ddof=1)/np.sqrt(len(data)))]
            writer.writerow([dim, count, *[f'{x:.10g}' for x in stats]])


if __name__ == '__main__':
    run(sys.stdout)
