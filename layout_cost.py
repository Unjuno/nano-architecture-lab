"""Replicate amplitude placement and attribute decision losses by reference correctness."""
import sys
from multiprocessing import Pool

import numpy as np

from amplitude_layout import (AGES, COUNT, MODES, PATTERNS, RHOS, SEEDS, TEST as PREVIOUS,
                              calibrate, check_levels, collect, contrasts, dataset,
                              read_levels, read_scales, read_tables, simulate, write_report)

TEST = range(78800, 79824)

CELLS = ('toward_correct', 'away_correct', 'toward_wrong', 'away_wrong')
METRICS = ('active', 'disagree', 'tie', 'toward', 'away', 'flips_vs_early',
           'vs_early', 'loss_correct', 'loss_wrong', 'harm', 'benefit', 'cost', 'saving',
           *('count_'+k for k in CELLS), *('loss_'+k for k in CELLS))


def decompose(exact, early, recent, target):
    """Signed loss for moving from early to recent. Exact denotes 384 float64 cosines."""
    ref = exact < 0
    changed = (early < 0) != (recent < 0)
    toward = changed & ((recent < 0) == ref)
    away = changed & ~toward
    correct = (ref == (target < 0)) & (target != 0)
    wrong = ~correct & (target != 0)
    cells = (toward & correct, away & correct, toward & wrong, away & wrong)
    shifts = away.astype(float)-toward
    delta = ((recent < 0).astype(float)-(early < 0))*target
    return np.stack([np.ones_like(target), changed, changed & (target == 0), toward, away,
                     shifts, delta, delta*correct, delta*wrong, delta > 0, delta < 0,
                     np.maximum(delta, 0.), np.maximum(-delta, 0.), *cells,
                     *(delta*cell for cell in cells)], axis=-1)


def aggregate(n, record):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, (pred, target, _) = record
        exact, early, recent = (pred[MODES.index(k)] for k in ('exact', 'early', 'recent'))
        values = decompose(exact, early, recent, target).mean(0)
        np.add.at(result, (dest[:, 0], dest[:, 2]), values)
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records):
    data = np.concatenate([aggregate(n, r) for n, r in records])
    write_report(out, contrasts(data), METRICS)


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    with open(sys.argv[2]) as stream:
        codebook = read_levels(stream)
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        for seeds, out in [(PREVIOUS, sys.argv[3]), (TEST, sys.argv[4])]:
            records = dataset(pool, scales, levels, training, codebook, seeds, simulate)
            with open(out, 'w') as stream:
                report(stream, records)
