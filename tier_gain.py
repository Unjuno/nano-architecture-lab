"""Weaken amplification only when the short window has marginal evidence."""
import argparse
import csv
import sys

import numpy as np

from adaptive_gain import GAIN
from dual_rank import DIMS, masks
from gain_interval import NOISES, observations


def gains(levels):
    weak, strong = masks(levels, (.01, .02))[-2:]
    return {'uniform': 1+.13*weak, 'strict': 1+.13*strong,
            'tier': 1+.04*weak+.09*strong}


def trial(dim, seed, noise, batch=32):
    rows = []
    for g, p, s, levels in observations(dim, seed, noise, batch):
        def delta(multiplier):
            up = np.minimum(1., g*multiplier)
            return ((up-g)*(p*(up+g)-2*s)).mean()

        fixed = delta(GAIN)
        bound = .8*fixed if dim == 15 else .0001
        scores = {name: delta(x[:, None]) for name, x in gains(levels).items()}
        rows.append({name: [d, fixed, d-bound, d-scores['uniform'], d-scores['strict']]
                     for name, d in scores.items()})
    return {name: np.mean([r[name] for r in rows], axis=0) for name in rows[0]}


def run(out, seeds):
    fields = ('vs_none', 'fixed', 'margin', 'vs_uniform', 'vs_strict')
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['noise', 'dim', 'method', *fields, *[f+'_se' for f in fields]])
    for noise in NOISES:
        for dim in DIMS:
            results = [trial(dim, seed, noise) for seed in seeds]
            for name in results[0]:
                x = np.array([r[name] for r in results])
                stats = [*x.mean(0), *(x.std(0, ddof=1)/np.sqrt(len(x)))]
                writer.writerow([noise, dim, name, *[f'{v:.10g}' for v in stats]])
            out.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(33600, 33664) if args.holdout else range(33400, 33432))
