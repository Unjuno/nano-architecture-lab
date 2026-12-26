"""Factorial history ablation for the state and state-target moments."""
import sys
from multiprocessing import Pool

import numpy as np

from cosine_window import (AGES, COUNT, KEEP, LENGTH, PATTERNS, RHOS, SEEDS, calibrate,
                           check_levels, collect, contrasts, evaluate, read_scales,
                           read_tables, sample, write_report)

TEST = range(72200, 73224)
WIDTHS = (2*KEEP, 4*KEEP)
# Index zero denotes full history. Each triple shortens C alone, h alone, then both.
PAIRS = [(0, 0)]+[pair for i in range(1, len(WIDTHS)+1) for pair in ((i, 0), (0, i), (i, i))]


def simulate(keys, values, weights, local, gain, corr):
    return evaluate(keys, values, weights, local, gain, corr, (LENGTH, *WIDTHS), PAIRS)


def draw(seeds, scales, levels, training):
    return sample(seeds, scales, levels, training, simulate, with_corr=True)


def dataset(pool, scales, levels, training, seeds=TEST):
    chunks = [seeds[i:i+6] for i in range(0, len(seeds), 6)]
    records = pool.starmap(draw, [(s, scales, levels, training) for s in chunks])
    return [(len(s), r) for s, r in zip(chunks, records, strict=True)]


EFFECTS = ('C', 'h', 'both', 'C_minus_h', 'interaction', 'C_after_h', 'h_after_C')
FIELDS = ('active', 'changed_C', 'changed_h', 'changed_both', *EFFECTS,
          *('mse_'+k for k in EFFECTS))
METRICS = tuple(f'w{width}_{key}' for width in WIDTHS for key in FIELDS)


def factorial(deltas):
    """Contrasts of three interventions, each already relative to full history."""
    c, h, both = deltas
    return c, h, both, c-h, both-c-h, both-h, both-c


def compare(predictions, target):
    ref = predictions[0]
    rows = []
    for triple in np.split(predictions[1:], len(WIDTHS)):
        flags = triple < 0
        flips = flags != (ref < 0)
        loss = (flags.astype(float)-(ref < 0))*target
        mse = (triple-target)**2-(ref-target)**2
        rows.append(np.stack([np.ones_like(ref), *flips, *factorial(loss), *factorial(mse)],
                             axis=-1).mean(0))
    return np.stack(rows, axis=1)


def aggregate(n, record):
    result = np.zeros((n, len(PATTERNS), len(WIDTHS), len(FIELDS)))
    if record is not None:
        dest, terms = record
        np.add.at(result, (dest[:, 0], dest[:, 2]), compare(*terms))
    return result.reshape(n, len(PATTERNS), -1)/(COUNT*len(RHOS)*len(AGES))


def report(out, records):
    data = np.concatenate([aggregate(n, r) for n, r in records])
    write_report(out, contrasts(data), METRICS)


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        report(sys.stdout, dataset(pool, scales, levels, training))
