"""Check whether the uncapped gate's advantage survives power calibration."""
import csv
import sys

import numpy as np

from age_gate import prefixes
from cap_order import variants
from compressed_power import LENGTHS
from key_chain import tangent_samples
from key_switch import path_gate, streams
from partition_gate import estimates, groups
from switch_power import calibrate


def compare(keys, power, signal, dim):
    samples = tangent_samples(keys)
    idx = groups(samples.shape[1], 8, 'blocks')
    sq = np.clip((keys[:, 1:]*keys[:, :-1]).sum(-1)**2, 0., 1.)
    dims = variants(estimates(samples, idx, .5, upper=None))
    dims['known'] = np.full((len(keys), 1), dim)
    out = {}
    for mode, d in dims.items():
        raw = path_gate(sq, d)
        for name, g in [('raw', raw), ('calibrated', calibrate(raw, power))]:
            risk = 1 + power*g**2 - 2*signal*g
            out[mode, name] = [g.mean(), risk.mean()]
    return out


def trial(dim, seed):
    rows = {}
    for old, new, keys in streams(dim, seed):
        if old == new:
            continue
        for n, power, signal in prefixes(keys, LENGTHS):
            results = compare(keys[:, 1:n+1], power[:, 1:], signal[:, 1:], dim)
            for key, values in results.items():
                rows.setdefault(key, []).append(values)
    return {k: np.mean(v, axis=0) for k, v in rows.items()}


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'cap', 'power', 'gate', 'risk', 'vs_after', 'after_se',
                     'vs_known', 'known_se', 'interaction', 'interaction_se'])
    for dim in (15, 12, 10, 5):
        trials = [trial(dim, seed) for seed in seeds]
        data = {k: np.array([t[k] for t in trials]) for k in trials[0]}
        for (mode, name), x in data.items():
            diff = x[:, 1] - data['after', name][:, 1]
            raw_diff = data[mode, 'raw'][:, 1] - data['after', 'raw'][:, 1]
            stats = list(x.mean(0))
            for group in (diff, x[:, 1] - data['known', name][:, 1], diff-raw_diff):
                stats.extend((group.mean(), group.std(ddof=1)/np.sqrt(len(x))))
            writer.writerow([dim, mode, name, *[f'{v:.10g}' for v in stats]])


if __name__ == '__main__':
    run(sys.stdout, range(31000, 31064))
