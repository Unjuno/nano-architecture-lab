"""Track bypass hysteresis on drifting correlations, one decision per write."""
import argparse
import csv
import sys

import numpy as np

from adaptive_gain import dimensions
from age_gate import prefixes
from high_corr import decisions
from key_switch import BEFORE, OFFSETS, path_gate, streams
from rank_gain import perturb
from rank_window import rolling
from trend_gain import classify

METHODS = ('instant', 'symmetric', 'late_start', 'late_stop')
START = np.array([0., .01, .02, 0.])[:, None]
STOP = np.array([0., -.01, 0., -.02])[:, None]
FIELDS = ('switches', 'active', 'vs_none', 'switch_diff', 'active_diff',
          'risk_diff', 'added', 'removed')
LENGTHS = tuple(range(BEFORE, BEFORE+max(OFFSETS)+1))


def oscillations(dim, seed, center, amplitude, batch, period):
    t = np.arange(LENGTHS[-1]-1)
    phases = np.arange(batch)[:, None]/batch
    schedule = center + amplitude*np.sin(2*np.pi*(phases + t/period))
    return next(streams(dim, seed, batch, aligned=True, schedule=schedule))[2]


def update(levels, overlap, pooled, previous, *, guarded=False):
    masks, _, gain, _ = decisions(levels, overlap)
    recent = overlap[:, -4:].mean(1)
    flat = classify(overlap) == 0
    threshold = np.where(pooled < 7, .94, .90)
    loose = (levels[0] >= .02**2) & (levels[1] >= .01**2)
    relaxed = masks[0] | (flat & (recent >= .9-1e-12) & loose)
    if guarded:
        # Compare immediate, unconditional delayed stop, and guarded delayed stop.
        stop = np.stack([np.zeros_like(pooled), np.full_like(pooled, -.02),
                         np.where(pooled >= 9, -.02, 0.)])
        boundary = threshold + np.where(previous, stop, 0.)
    else:
        boundary = threshold + np.where(previous, STOP, START)
    bypass = flat & (recent >= boundary-1e-12)
    return bypass, relaxed | bypass, gain


def metrics(active, prior, change):
    flips = (active != prior).astype(float)
    extra = active & ~active[:1]
    missing = ~active & active[:1]
    effect = active*change
    return np.stack([flips, active, effect, flips-flips[:1],
                     active.astype(float)-active[:1], effect-effect[:1],
                     extra*change, -(missing*change)], axis=-1).mean(1)


def trial(dim, seed, center, amplitude, noise, batch=16, period=12, *, guarded=False):
    keys = perturb(oscillations(dim, seed, center, amplitude, batch, period), seed, noise)
    traces = rolling(keys[:, 1:], lengths=LENGTHS, windows=(0, 20))
    latch = np.zeros((3 if guarded else len(METHODS), batch), dtype=bool)
    rows = []
    for (n, p, s), (m, levels) in zip(prefixes(keys, LENGTHS), traces, strict=True):
        assert n == m
        k = keys[:, 1:n+1]
        overlap = np.clip(np.abs((k[:, 1:]*k[:, :-1]).sum(-1)), 0., 1.)
        after, pooled = dimensions(k)
        latch, active, gain = update(levels, overlap, pooled[:, 0], latch, guarded=guarded)
        if n > BEFORE:
            g = path_gate(overlap**2, after)
            up = np.minimum(1., g*gain[:, None])
            change = ((up-g)*(p[:, 1:]*(up+g)-2*s[:, 1:])).mean(1)
            rows.append(metrics(active, prior, change))
        prior = active
    return np.mean(rows, axis=0)


def run(out, seeds, periods=(12,), amplitudes=(.015, .035), *, guarded=False):
    methods = ('instant', 'late_stop', 'guarded') if guarded else METHODS
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'center', 'amplitude', 'period', 'noise', 'method',
                     *FIELDS, *[k+'_se' for k in FIELDS]])
    for dim in (5, 6, 8, 10):
        for center in (.90, .94):
            for amp in amplitudes:
                for period in periods:
                    for noise in (0., .1):
                        x = np.array([trial(dim, seed, center, amp, noise, period=period, guarded=guarded)
                                      for seed in seeds])
                        stats = np.hstack((x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))))
                        for method, row in zip(methods, stats, strict=True):
                            writer.writerow([dim, center, amp, period, noise, method,
                                             *[f'{v:.10g}' for v in row]])
                        out.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--holdout', action='store_true')
    mode.add_argument('--guarded', action='store_true')
    args = parser.parse_args()
    if args.guarded:
        run(sys.stdout, range(35700, 35716), periods=(6, 12, 24), guarded=True)
    else:
        run(sys.stdout, range(35600, 35632) if args.holdout else range(35500, 35516))
