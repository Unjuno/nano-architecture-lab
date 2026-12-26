"""Pair discrete and continuous readout scaling on identical observations."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from block_fallback import terms
from block_energy import paired_schedules, weak_blocks
from tail_scale import read_scales
from value_switch import decide

CASES = ((.1, .1), (.2, .2), (.3, .3), (.4, .4), (.1, .4), (.4, .1))
RULES = ('short', 'linear', 'plateau', 'soft_parent', 'parent')
FIELDS = ('vs_native', 'vs_short', 'vs_linear')


def multipliers(short, long, scales):
    _, neg, mid, pos = scales
    hard = np.asarray(scales)[decide(short)+2]
    linear = np.interp(short, [-.4, 0., .4], [neg, mid, pos])
    plateau = np.interp(short, [-.4, -.1, .1, .4], [neg, mid, mid, pos])
    parent = np.interp(long, [-.4, 0., .4], [neg, mid, pos])
    weak = weak_blocks(short)
    return np.stack([hard, linear, plateau, np.where(weak, parent, linear), parent])


def trial(seed, scales, rho, batch=8):
    means = paired_schedules(seed, batch, CASES)
    (short, long, _), a, b, _ = terms(seed, rho, means, batch)
    m = multipliers(short, long, scales)
    loss = ((m-1)*((m+1)*a-2*b)).sum(-1).mean(-1)
    pairs = loss[:, :-1].reshape(len(RULES), len(CASES), 2)
    combined = np.concatenate([pairs.mean(2), loss[:, -1:]], axis=1)
    return np.stack([combined, combined-combined[0], combined-combined[1]], axis=-1)


def run(out, selection):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'before', 'after', 'rule', *FIELDS, *[f+'_se' for f in FIELDS]])
    scales = read_scales(selection)
    with Pool(4) as pool:
        for rho in (.93, .98):
            x = np.array(pool.starmap(trial, [(seed, scales, rho) for seed in range(42000, 42064)]))
            stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
            for rule, table in zip(RULES, stats, strict=True):
                for case, row in zip((*CASES, ('iid', 'iid')), table, strict=True):
                    writer.writerow([rho, *case, rule, *[f'{v:.10g}' for v in row]])
            out.flush()


if __name__ == '__main__':
    run(sys.stdout, sys.stdin)
