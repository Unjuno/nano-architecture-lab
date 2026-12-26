"""Stress frozen block multipliers with weak, randomly timed reversals."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from block_scale import KEEP, RULES, simulate
from block_transfer import LABELS, schedules
from tail_scale import read_scales
from value_switch import decide

STRENGTHS = (0., .1, .2, .3, .4)
SELECTED = ('recent', 'block24', 'block96')
FIELDS = ('vs_native', 'vs_recent', 'vs_block96', 'wrong', 'wrong_vs_block96')


def mismatch(dots, expected, width):
    """Compare block decisions to true per-transition regimes on older positions."""
    stop = dots.shape[1]-KEEP
    grouped = dots[:, :stop].copy()
    for i in range(0, stop, width):
        start = max(0, i-1)
        end = min(i+width-1, stop)
        grouped[:, start:end] = dots[:, start:end].mean(1, keepdims=True)
    return (decide(grouped) != decide(expected[:, 1:stop+1])).mean()


def trial(seed, strength, scales, batch=8):
    means = tuple(x*(strength/.4) for x in schedules(seed, batch, 3))
    observed = {}

    def collect(dots):
        for width in (24, 96):
            observed[width] = np.array([mismatch(d, m, width)
                                        for d, m in zip(dots[:2], means, strict=True)])

    result = simulate(seed, .98, means, scales, batch, observer=collect)
    rows = []
    for name in SELECTED:
        wrong = observed.get(int(name[5:]) if name.startswith('block') else 0)
        if wrong is None:
            wrong = np.full(2, np.nan)
        rows.append(np.column_stack([result[RULES.index(name), :2], wrong, wrong-observed[96]]))
    return np.array(rows)


def run(out, selection):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['strength', 'corr', 'rule', *FIELDS, *[f+'_se' for f in FIELDS]])
    scales = read_scales(selection)
    with Pool(4) as pool:
        for strength in STRENGTHS:
            x = np.array(pool.starmap(trial, [(seed, strength, scales)
                                              for seed in range(41600, 41632)]))
            stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
            for rule, table in zip(SELECTED, stats, strict=True):
                for label, row in zip(LABELS[:2], table, strict=True):
                    writer.writerow([strength, label, rule,
                                     *['' if np.isnan(v) else f'{v:.10g}' for v in row]])
            out.flush()


if __name__ == '__main__':
    run(sys.stdout, sys.stdin)
