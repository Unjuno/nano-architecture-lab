"""Tune a causal three-way correlation rule on direction-specific recall margins."""
import argparse
import csv
import itertools
import sys

import numpy as np

from adaptive_gain import GAIN
from dual_rank import DIMS
from gain_interval import observations
from key_switch import OFFSETS
from tier_gain import gains
from timing_gate import LAGS

GRID = np.arange(25)/100 + 1
LABELS = ('flat', 'rising', 'falling')
CONDITIONS = tuple(itertools.product((0., .1), DIMS, LAGS, LABELS[1:]))


def classify(overlap):
    diff = overlap[:, -4:].mean(1) - overlap[:, :-4].mean(1)
    return np.where(diff > .08, 1, np.where(diff < -.08, 2, 0))


def surface(g, p, s, levels, overlap, truth):
    active = gains(levels)['strict'] > 1
    label = classify(overlap)
    # Sum the quadratic terms for each sequence, correcting any clipped gates.
    old, power, signal = g[:, :-1], p[:, :-1], s[:, :-1]
    x = np.r_[GRID, GAIN]-1
    linear = (2*old*(power*old-signal)).sum(1)
    quadratic = (old**2*power).sum(1)
    change = (linear[:, None]+quadratic[:, None]*x)*x
    for i, j in zip(*np.where(old*GRID[-1] > 1)):
        raw = old[i, j]*(1+x)
        clipped = np.minimum(1., raw)
        change[i] += (clipped-raw)*(power[i, j]*(clipped+raw)-2*signal[i, j])
    change /= g.shape[1]
    groups = (label[:, None] == np.arange(3)) & active[:, None]
    curves = groups.T @ change[:, :-1] / len(g)
    return curves, change[:, -1].mean(), (label == truth).mean(), active.mean()


def trial(dim, seed, noise, lag, batch=32):
    rows = []
    seq = observations(dim, seed, noise, batch, lag=lag, with_overlap=True)
    for i, args in enumerate(seq):
        direction, pos = divmod(i, len(OFFSETS))
        truth = direction+1 if OFFSETS[pos] > lag else 0
        rows.append(surface(*args, truth))
    return tuple(np.array(col).reshape(2, len(OFFSETS), *np.shape(col[0])).mean(1)
                 for col in zip(*rows))


def sample(seed):
    rows = [trial(dim, seed, noise, lag) for noise, dim, lag in
            itertools.product((0., .1), DIMS, LAGS)]
    curves, fixed, accuracy, active = (np.concatenate(v) for v in zip(*rows))
    limits = np.where([dim == 15 for _, dim, _, _ in CONDITIONS], .8*fixed, .0001)
    return curves, fixed, limits, accuracy, active


def select(curves, limits, uniform=False, *, minimax=False):
    choices = (np.repeat(np.arange(len(GRID))[:, None], 3, axis=1) if uniform else
               np.array(list(itertools.product(range(len(GRID)), repeat=3))))
    margins = sum(curves[:, j, choices[:, j]] for j in range(3))-limits[:, None]
    worst = margins.max(0)
    failures = (margins > 0).sum(0)
    priorities = (failures, worst) if minimax else (worst, failures)
    order = np.lexsort((margins.mean(0), *priorities))
    return choices[order[0]]


def policies(curves, limits, selection):
    if selection is None:
        return {'strict': np.full(3, 13), 'uniform': select(curves, limits, True),
                'trend': select(curves, limits),
                'uniform_minimax': select(curves, limits, True, minimax=True),
                'trend_minimax': select(curves, limits, minimax=True)}
    result = {}
    for row in csv.DictReader(selection):
        key = row['method']
        indices = np.array([int(row[name+'_step']) for name in LABELS])
        if np.any((indices < 0) | (indices >= len(GRID))):
            raise ValueError('gain outside grid')
        if not np.array_equal(result.setdefault(key, indices), indices):
            raise ValueError('inconsistent selection')
    if set(result) != {'strict', 'uniform', 'trend', 'uniform_minimax', 'trend_minimax'}:
        raise ValueError('missing policy')
    return result


def run(out, seeds, selection=None):
    curves, fixed, limits, accuracy, active = map(np.array, zip(*(sample(s) for s in seeds)))
    rules = policies(curves.mean(0), limits.mean(0), selection)
    scores = {key: sum(curves[:, :, j, idx] for j, idx in enumerate(rule))
              for key, rule in rules.items()}
    writer = csv.writer(out, lineterminator='\n')
    fields = ('accuracy', 'active', 'fixed', 'vs_none', 'margin', 'vs_strict', 'vs_uniform')
    writer.writerow(['noise', 'dim', 'lag', 'direction', 'method', *[k+'_step' for k in LABELS],
                     *fields, *[f+'_se' for f in fields]])
    for method, effect in scores.items():
        x = np.stack([accuracy, active, fixed, effect, effect-limits,
                      effect-scores['strict'], effect-scores['uniform']], axis=-1)
        stats = np.hstack((x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))))
        for cond, row in zip(CONDITIONS, stats, strict=True):
            writer.writerow([*cond, method, *rules[method], *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--confirm', action='store_true')
    parser.add_argument('--selection', type=argparse.FileType('r'))
    args = parser.parse_args()
    if args.confirm and not args.selection:
        parser.error('--confirm requires --selection')
    seeds = range(34300, 34332) if args.selection else range(34200, 34216)
    run(sys.stdout, range(34500, 34532) if args.confirm else seeds, args.selection)
