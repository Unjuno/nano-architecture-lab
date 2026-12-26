"""Cross the dimension cutoff while preserving the boundary key and correlation."""
import argparse
import csv
import itertools
import sys

import numpy as np

from adaptive_gain import dimensions
from age_gate import prefixes
from high_corr import decisions
from hysteresis import LENGTHS
from key_chain import tangent_samples
from key_switch import BEFORE, path_gate, streams
from partition_gate import estimates
from rank_gain import perturb
from rank_window import rolling
from trend_gain import classify

SHIFTS = ((5, 10), (10, 5), (6, 8), (8, 6))
METHODS = ('full', 'full_hold', 'recent', 'recent_hold', 'known')
FIELDS = ('wrong_steps', 'first_delay', 'never', 'wrong_last', 'switches', 'active',
          'vs_none', 'vs_full', 'vs_known', 'wrong_diff', 'delay_diff', 'switch_diff')


def shift_keys(old, new, seed, rho, batch):
    """Map the new chain's first key to the last old key by reflection."""
    if not (2 <= old <= 15 and 2 <= new <= 15):
        raise ValueError('invalid subspace dimension')
    keys = next(streams(old, seed, batch, aligned=True, shifts=((rho, rho),)))[2]
    # An independent chain in the first new coordinates shares the boundary.
    chain = next(streams(new, seed+1000000, batch, aligned=True, shifts=((rho, rho),)))[2]
    v = chain[:, 1:2] - keys[:, BEFORE:BEFORE+1]
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    tail = chain[:, 2:2+(keys.shape[1]-BEFORE-1)]
    keys[:, BEFORE+1:] = tail - 2*(tail*v).sum(-1, keepdims=True)*v
    return keys


def step(levels, overlap, pooled, recent, target, previous, bypass):
    estimates_by_rule = np.stack([pooled, pooled, recent, recent])
    thresholds = np.full_like(estimates_by_rule, 7.)
    if previous is not None:
        thresholds[1::2] += np.where(previous[1:4:2], -.5, .5)
    high = np.vstack((estimates_by_rule >= thresholds, np.full(len(pooled), target >= 7)))
    boundary = np.where(high, .90, .94) - .02*(bypass & (pooled >= 9))
    bypass = (classify(overlap) == 0) & (overlap[:, -4:].mean(1) >= boundary-1e-12)
    masks, _, gain, _ = decisions(levels, overlap)
    return high, bypass, bypass | masks[-1], gain


def summarize(wrong, switches, active, risk):
    # Count consecutive misses before first correct classification, capped at 24.
    delay = np.logical_and.accumulate(wrong, axis=0).sum(0).mean(1)
    misses = wrong.sum(0).mean(1)
    flips, on, loss = [v.mean(axis=(0, 2)) for v in (switches, active, risk)]
    return np.column_stack([misses, delay, wrong.all(0).mean(1), wrong[-1].mean(1),
                            flips, on, loss, loss-loss[0], loss-loss[-1],
                            misses-misses[0], delay-delay[0], flips-flips[0]])


def trace(old, new, rho, noise, seed, batch, window):
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)
    yield from trace_keys(keys, old, new, window)


def trace_keys(keys, old, new, window, *, extra_gains=None, with_power=False):
    batch = len(keys)
    traces = rolling(keys[:, 1:], lengths=LENGTHS, windows=(0, 20))
    high = None
    bypass = np.zeros((len(METHODS), batch), bool)
    for (n, p, s), (m, levels) in zip(prefixes(keys, LENGTHS), traces, strict=True):
        assert n == m
        k = keys[:, 1:n+1]
        overlap = np.clip(np.abs((k[:, 1:]*k[:, :-1]).sum(-1)), 0., 1.)
        after, pooled = dimensions(k)
        samples = tangent_samples(k[:, -window:])
        recent = estimates(samples, [np.arange(samples.shape[1])], 4)[:, 0]
        target = old if n == BEFORE else new
        high, bypass, active, gain = step(levels, overlap, pooled[:, 0], recent,
                                          target, high, bypass)
        if n > BEFORE:
            g = path_gate(overlap**2, after)
            up = np.minimum(1., g*gain[:, None])
            change = (up-g)*(p[:, 1:]*(up+g)-2*s[:, 1:])
            if extra_gains is None:
                yield high, active, prior, change
            else:
                scaled = np.minimum(1., g[None]*np.asarray(extra_gains)[:, None, None])
                delta = (scaled-g)*(p[:, 1:]*(scaled+g)-2*s[:, 1:])
                row = (active, change.mean(1), delta.mean(2))
                if with_power:
                    # Clean squared norms, excluding anchor. No target correlations.
                    row += (p[:, 1:] - .03**2, g)
                yield row
        prior = active


def trial(old, new, rho, noise, seed, batch=16, window=12):
    rows = []
    for high, active, prior, change in trace(old, new, rho, noise, seed, batch, window):
        rows.append((high != (new >= 7), active != prior, active, active*change.mean(1)))
    return summarize(*map(np.array, zip(*rows)))


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['old', 'new', 'rho', 'noise', 'mode', *FIELDS,
                     *[f+'_se' for f in FIELDS]])
    for old, new in SHIFTS:
        cells = []
        for rho, noise in itertools.product((.91, .93), (0., .1)):
            x = np.array([trial(old, new, rho, noise, seed) for seed in seeds])
            cells.append((rho, noise, x))
        avg = np.mean([x for _, _, x in cells], axis=0)
        for rho, noise, x in [*cells, ('all', 'all', avg)]:
            stats = np.hstack((x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))))
            for name, row in zip(METHODS, stats, strict=True):
                writer.writerow([old, new, rho, noise, name, *[f'{v:.10g}' for v in row]])
        out.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(36800, 36832) if args.holdout else range(36700, 36716))
