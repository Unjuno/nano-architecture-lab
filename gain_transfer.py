"""Fit a bounded multiplier at d=15 and freeze it across ages and dimensions."""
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

BANDS = ('1', '2-7', '8-15', '16+')
TRAIN = range(31100, 31132)
TEST = range(31200, 31264)


def observations(dim, seed, known=False):
    for old, new, keys in streams(dim, seed):
        if old == new:
            continue
        for n, power, signal in prefixes(keys, LENGTHS):
            k = keys[:, 1:n+1]
            samples = tangent_samples(k)
            idx = groups(samples.shape[1], 8, 'blocks')
            dims = variants(estimates(samples, idx, .5, upper=None))
            sq = np.clip((k[:, 1:]*k[:, :-1]).sum(-1)**2, 0., 1.)
            d = dim if known else dims['after']
            yield (path_gate(sq, d), path_gate(sq, dims['uncapped']),
                   power[:, 1:], signal[:, 1:])


def bands(n):
    # Index zero is reserved for the latest write.
    return np.searchsorted([0, 1, 7, 15], np.arange(n)[::-1], side='left')


def moments(g, u, p, s):
    """Equal weight per prefix. Sum within bands before fitting a global gain."""
    index = bands(g.shape[1])
    return np.array([np.bincount(index, weights=x.mean(0), minlength=5)[1:] / len(index)
                     for x in (g*u, g*g, g*s, g*g*p)])


def fit(stats):
    # All non-latest gates are at most 0.75 on these streams.
    gu, gg, gs, gpg = stats
    return {'match': np.clip(gu.sum()/gg.sum(), 1., 4/3),
            'single': np.clip(gs.sum()/gpg.sum(), 1., 4/3),
            'banded': np.clip(gs/gpg, 1., 4/3)}


def gates(g, u, p, gains):
    by_age = np.r_[1., gains['banded']][bands(g.shape[1])]
    return {'after': g, 'uncapped': u,
            'match': np.minimum(1., g*gains['match']),
            'single': np.minimum(1., g*gains['single']),
            'banded': np.minimum(1., g*by_age),
            'calibrated': calibrate(g, p)}


def trial(dim, seed, gains):
    rows = {}
    for g, u, p, s in observations(dim, seed):
        index = bands(g.shape[1])
        for method, gate in gates(g, u, p, gains).items():
            risk = 1 + p*gate**2 - 2*s*gate
            for i, label in enumerate(('all', *BANDS)):
                mask = index == i if i else slice(None)
                rows.setdefault((label, method), []).append(
                    (gate[:, mask].mean(), risk[:, mask].mean()))
    return {k: np.mean(v, axis=0) for k, v in rows.items()}


def run(out):
    gains = fit(np.mean([moments(*obs) for seed in TRAIN
                         for obs in observations(15, seed)], axis=0))
    writer = csv.writer(out, lineterminator='\n')
    references = ('after', 'uncapped', 'single')
    writer.writerow(['dim', 'age', 'method', 'gain', 'gate', 'risk',
                     *[key for ref in references for key in ('vs_'+ref, ref+'_se')]])
    for dim in (15, 12, 10, 5):
        trials = [trial(dim, seed, gains) for seed in TEST]
        data = {k: np.array([t[k] for t in trials]) for k in trials[0]}
        for (age, method), x in data.items():
            gain = gains.get(method)
            if method == 'banded':
                gain = None if age == 'all' else gain[BANDS.index(age)]
            stats = list(x.mean(0))
            for ref in references:
                diff = x[:, 1] - data[age, ref][:, 1]
                stats.extend((diff.mean(), diff.std(ddof=1)/np.sqrt(len(diff))))
            writer.writerow([dim, age, method, '' if gain is None else f'{gain:.10g}',
                             *[f'{v:.10g}' for v in stats]])


if __name__ == '__main__':
    run(sys.stdout)
