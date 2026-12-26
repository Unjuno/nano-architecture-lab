"""Freeze only the inputs to the bypass latch, leaving all readout paths live."""
import argparse
import csv
import sys

import numpy as np

from adaptive_gain import dimensions
from age_gate import prefixes
from high_corr import decisions
from hysteresis import LENGTHS, oscillations
from key_switch import path_gate
from rank_gain import perturb
from rank_window import rolling
from trend_gain import classify

# Columns select live recent correlation, live cutoff at 7 and live guard at 9.
MODES = {'live': (1, 1, 1), 'freeze_corr': (0, 1, 1), 'freeze_dim': (1, 0, 0),
         'freeze_both': (0, 0, 0), 'freeze_7': (1, 0, 1), 'freeze_9': (1, 1, 0)}
LIVE = np.asarray(list(MODES.values()), dtype=bool).T[:, :, None]
FIELDS = ('switches', 'active', 'vs_none', 'switch_diff', 'risk_diff',
          'bypass_flips', 'switch_corr', 'switch_dim', 'risk_corr', 'risk_dim')


def inputs(overlap, pooled):
    return np.array([overlap[:, -4:].mean(1), pooled >= 7, pooled >= 9])


def update(levels, overlap, current, frozen, previous):
    recent, above7, above9 = np.where(LIVE, current[:, None], frozen[:, None])
    boundary = np.where(above7, .90, .94) - .02*(previous & above9.astype(bool))
    flat = classify(overlap) == 0
    bypass = flat & (recent >= boundary-1e-12)
    masks, _, gain, _ = decisions(levels, overlap)
    return bypass, bypass | masks[-1], gain


def split(values):
    live, dim_only, corr_only, frozen = values[:4]
    corr = ((live-dim_only)+(corr_only-frozen))/2
    dim = ((live-corr_only)+(dim_only-frozen))/2
    return corr, dim


def trace(dim, seed, center, amplitude, noise, batch, period, *, raw_dim=False):
    keys = perturb(oscillations(dim, seed, center, amplitude, batch, period), seed, noise)
    traces = rolling(keys[:, 1:], lengths=LENGTHS, windows=(0, 20))
    for (n, p, s), (m, levels) in zip(prefixes(keys, LENGTHS), traces, strict=True):
        assert n == m
        k = keys[:, 1:n+1]
        overlap = np.clip(np.abs((k[:, 1:]*k[:, :-1]).sum(-1)), 0., 1.)
        after, pooled = dimensions(k)
        current = pooled[:, 0] if raw_dim else inputs(overlap, pooled[:, 0])
        g = path_gate(overlap**2, after)
        yield levels, overlap, current, g, p[:, 1:], s[:, 1:]


def trial(dim, seed, center, amplitude, noise, batch=16, period=12):
    latch = np.zeros((len(MODES), batch), dtype=bool)
    rows = []
    stream = trace(dim, seed, center, amplitude, noise, batch, period)
    for i, (levels, overlap, current, g, p, s) in enumerate(stream):
        if i == 0:
            frozen = current
        last = latch
        latch, active, gain = update(levels, overlap, current, frozen, last)
        if i:
            up = np.minimum(1., g*gain[:, None])
            change = ((up-g)*(p*(up+g)-2*s)).mean(1)
            rows.append(np.stack([(active != prior).mean(1), active.mean(1),
                                  (active*change).mean(1), (latch != last).mean(1)]))
        prior = active
    switches, active, risk, bypass = np.mean(rows, axis=0)
    contributions = np.array([*split(switches), *split(risk)])
    return np.column_stack([switches, active, risk, switches-switches[0],
                            risk-risk[0], bypass, np.tile(contributions, (len(MODES), 1))])


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'center', 'amplitude', 'noise', 'mode', *FIELDS,
                     *[k+'_se' for k in FIELDS]])
    cells = []
    for dim in (5, 6, 8, 10):
        for center in (.90, .94):
            for amp in (.015, .035):
                for noise in (0., .1):
                    x = np.array([trial(dim, seed, center, amp, noise) for seed in seeds])
                    cells.append(((dim, center, amp, noise), x))
    raw = cells.copy()
    for dim in (5, 6, 8, 10, 'all'):
        avg = np.mean([x for key, x in raw if key[0] == dim or dim == 'all'], axis=0)
        cells.append(((dim, 'all', 'all', 'all'), avg))
    for key, x in cells:
        stats = np.hstack((x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))))
        for mode, row in zip(MODES, stats, strict=True):
            writer.writerow([*key, mode, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(36000, 36032) if args.holdout else range(35900, 35916))
