"""Check when the distance gate misses weak or unaligned alternating signals."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from block_fallback import WIDTH
from block_scale import LENGTH
from neighbor_gate import read_scales, read_tables, sample, scores

CASES = [(s, offset) for s in (.1, .2, .3, .4) for offset in (0, WIDTH//2)]


def schedules(batch):
    return [np.broadcast_to(sign*s*(-1.)**((np.arange(LENGTH)+offset)//WIDTH), (batch, LENGTH))
             for s, offset in CASES for sign in (1, -1)]


def trial(seed, scales, levels, batch=8):
    x = sample(seed, .98, scales, batch, schedules(batch))
    y = scores(x, levels)
    values = np.column_stack([y['quarter'][:, 1], y['gate'][:, 1], y['gate'][:, 2],
                              y['gate'][:, 3], y['gate'][:, -2:]])
    return values[:-1].reshape(len(CASES), 2, -1).mean(1)


def run(out, scales, levels):
    writer = csv.writer(out, lineterminator='\n')
    fields = ('quarter_vs_shared', 'gate_vs_shared', 'gate_vs_quarter', 'gate_vs_random',
              'eligible_edges', 'kept_edges')
    writer.writerow(['strength', 'offset', *fields, *[k+'_se' for k in fields]])
    with Pool(4) as pool:
        y = np.array(pool.starmap(trial, [(s, scales, levels) for s in range(44500, 44564)]))
    stats = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))])
    for case, row in zip(CASES, stats, strict=True):
        writer.writerow([*case, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        run(sys.stdout, read_scales(sys.stdin), read_tables(stream)['shared', 'before'])
