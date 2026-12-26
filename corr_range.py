"""Map the benefit of overriding spectral screening across stationary correlations."""
import argparse
import csv
import sys

import numpy as np

from adaptive_gain import dimensions
from age_gate import prefixes
from compressed_power import LENGTHS
from high_corr import decisions
from key_switch import path_gate, streams
from rank_gain import perturb
from rank_window import rolling
from trend_gain import classify

DIMS = (5, 8, 10, 12, 15)
RHOS = (.5, .65, .75, .8, .85, .875, .89, .9, .91, .925, .95, .98)
FIELDS = ('eligible', 'extra', 'forced_extra', 'relaxed', 'bypass', 'vs_relaxed',
          'forced_vs_loose', 'forced_vs_none', 'missed', 'stable_vs_relaxed')


def score(g, p, s, levels, overlap):
    masks, _, gain, eligible = decisions(levels, overlap)
    flat = classify(overlap) == 0
    loose = (levels[0] >= .02**2) & (levels[1] >= .01**2)
    direct = masks[0] | eligible
    # Avoid classifying exact threshold ties by round-off in unit-vector products.
    stable = flat & (overlap[:, -4:].mean(1) >= .9-1e-12)
    up = np.minimum(1., gain[:, None]*g)
    delta = ((up-g)*(p*(up+g)-2*s)).mean(1)
    extension = flat & ~loose
    actual = eligible & ~loose
    return np.mean([eligible, actual, extension, masks[-1]*delta, direct*delta,
                    actual*delta, extension*delta, (masks[0] | flat)*delta,
                    (extension & ~eligible)*delta, (stable & ~loose)*delta], axis=1)


def observations(dim, seed, rho, noise, batch):
    keys = next(streams(dim, seed, batch, aligned=True, shifts=((rho, rho),)))[2]
    data = perturb(keys, seed, noise)
    traces = rolling(data[:, 1:], windows=(0, 20))
    for (n, p, s), (m, levels) in zip(prefixes(data, LENGTHS), traces, strict=True):
        assert m == n
        k = data[:, 1:n+1]
        overlap = np.clip(np.abs((k[:, 1:]*k[:, :-1]).sum(-1)), 0., 1.)
        after, pooled = dimensions(k)
        g = path_gate(overlap**2, after)
        yield g, p[:, 1:], s[:, 1:], levels, overlap, pooled[:, 0]


def trial(dim, seed, rho, noise, batch=16):
    stream = observations(dim, seed, rho, noise, batch)
    return np.mean([score(*row[:-1]) for row in stream], axis=0)


def run(out, seeds, rhos=RHOS):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'noise', 'rho', *FIELDS, *[k+'_se' for k in FIELDS]])
    for dim in DIMS:
        for noise in (0., .1):
            for rho in rhos:
                x = np.array([trial(dim, seed, rho, noise) for seed in seeds])
                stats = [*x.mean(0), *(x.std(0, ddof=1)/np.sqrt(len(x)))]
                writer.writerow([dim, noise, rho, *[f'{v:.10g}' for v in stats]])
            out.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(35200, 35232) if args.holdout else range(35100, 35116))
