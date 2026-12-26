"""Is matching a decoder switch to the right sequence better than permuting it?"""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from phase_levels import BLOCKS, CASES, ENDS, boundaries, observations, read_tables
from tail_scale import read_scales

RULES = ('known', 'estimated', 'refit')
FIELDS = ('vs_shared', 'shuffled_vs_shared', 'alignment', 'direction_gap_change')


def contrast(x, cut, table, shared):
    """Average over every permutation within a seed, condition and initial sign."""
    code = x[..., 0].astype(int)
    base = shared[code]
    def change(levels):
        m = levels[code]
        return (m-base)*((m+base)*x[..., 1]-2*x[..., 2])
    pre, post = map(change, table)
    after = np.arange(BLOCKS) >= cut[..., None]
    actual = np.where(after, post, pre).sum(-1).mean(-1)
    prob = after.mean(-2, keepdims=True)
    shuffled = (pre+prob*(post-pre)).sum(-1).mean(-1)
    return actual, shuffled


def trial(seed, rho, scales, tables, batch=8):
    x = observations(seed, rho, scales, batch)
    cuts = boundaries(x)
    rows = []
    for rule in RULES:
        name = 'estimated' if rule == 'refit' else 'known'
        cut = cuts['known' if rule == 'known' else 'estimated']
        book = [tables[name, phase] for phase in ('before', 'after')]
        actual, shuffled = contrast(x, cut, book, tables['shared', 'before'])
        # iid has no true reversal, so it is excluded from the alignment test.
        a = actual[:-1].reshape(len(CASES), 2)
        b = shuffled[:-1].reshape(len(CASES), 2)
        rows.append(np.stack([a.mean(1), b.mean(1), (a-b).mean(1), a[:, 0]-a[:, 1]], axis=-1))
    return np.stack(rows)


def run(out, scales, tables):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'before', 'after', 'method', *FIELDS, *[f+'_se' for f in FIELDS]])
    with Pool(4) as pool:
        for rho in ENDS:
            jobs = [(seed, rho, scales, tables) for seed in range(43600, 43664)]
            x = np.array(pool.starmap(trial, jobs))
            x = np.concatenate([x, x.mean(2, keepdims=True)], axis=2)
            stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
            for name, block in zip(RULES, stats, strict=True):
                for case, row in zip((*CASES, ('all', 'all')), block, strict=True):
                    writer.writerow([rho, *case, name, *[f'{v:.10g}' for v in row]])
            out.flush()


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        run(sys.stdout, read_scales(sys.stdin), read_tables(stream))
