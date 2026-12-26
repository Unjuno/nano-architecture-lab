"""Learn one shared amplitude for a packed sign history on independent proposals."""
import csv
import sys
from functools import partial
from multiprocessing import Pool

import numpy as np

from quantized_history import (AGES, COUNT, LENGTH, PATTERNS, RHOS, SEEDS, WINDOW,
                               calibrate, check_levels, collect, contrasts,
                               evaluate_histories, histories, pack, read_scales,
                               read_tables, sample, unpack, write_report)
from routed_loss import candidates

TRAIN = range(74600, 75112)
TEST = range(75200, 76224)
OLD = slice(-2*WINDOW, -WINDOW)
MODES = ('full', 'exact', 'drop', 'fixed', 'learned', 'q2')


def statistics(corr):
    old = corr[:, OLD]
    signs = 2*unpack(pack(old, 1), 1)
    return np.array([(old*signs).sum(), old.size, (old**2).sum()])


def fit(stats):
    cross, count, _ = stats.sum(0)
    if count <= 0:
        raise ValueError('no active proposals')
    return np.clip(cross/count, 0., 1.)


def train(out, scales, levels, training, seeds=TRAIN):
    stats = np.stack([statistics(candidates(s, scales, levels, training)[1]) for s in seeds])
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample', 'seeds', 'active', 'amplitude', 'loo_min', 'loo_max',
                     'mse_learned', 'mse_fixed', 'mse_drop'])
    blocks = [('all', stats), *[(f'quarter_{i+1}', b)
                                 for i, b in enumerate(np.array_split(stats, 4))]]
    for label, block in blocks:
        total = block.sum(0)
        cross, count, square = total
        a = fit(block)
        deleted = total-block
        if np.any(deleted[:, 1] <= 0):
            raise ValueError('need more than one active seed')
        loo = np.clip(deleted[:, 0]/deleted[:, 1], 0., 1.)
        def mse(x):
            return (square-2*x*cross)/count+x*x
        writer.writerow([label, len(block), int(count/WINDOW), a, loo.min(), loo.max(),
                         mse(a), mse(.5), mse(0.)])
    return fit(stats)


def variants(corr, amplitude):
    if not 0 <= amplitude <= 1:
        raise ValueError('invalid magnitude')
    full, exact, drop = histories(corr, (LENGTH, 2*WINDOW, WINDOW))
    fixed, learned, q2 = (drop.copy() for _ in range(3))
    payload = pack(corr[:, OLD], 1)
    fixed[:, OLD] = unpack(payload, 1)
    learned[:, OLD] = fixed[:, OLD]*(2*amplitude)
    q2[:, OLD] = unpack(pack(corr[:, OLD], 2), 2)
    return np.stack([full, exact, drop, fixed, learned, q2])


def simulate(keys, values, weights, local, gain, corr, *, amplitude):
    return evaluate_histories(keys, values, weights, local, gain, variants(corr, amplitude),
                              [(i, i) for i in range(len(MODES))])


def draw(seeds, scales, levels, training, amplitude):
    return sample(seeds, scales, levels, training, partial(simulate, amplitude=amplitude),
                  with_corr=True)


def dataset(pool, scales, levels, training, amplitude, seeds=TEST):
    chunks = [seeds[i:i+6] for i in range(0, len(seeds), 6)]
    records = pool.starmap(draw, [(s, scales, levels, training, amplitude) for s in chunks])
    return [(len(s), r) for s, r in zip(chunks, records, strict=True)]


CONTROLS = ('drop', 'fixed', 'q2')
METRICS = ('active', *('changed_exact_'+m for m in MODES[2:]),
           *('changed_full_'+m for m in MODES[2:]),
           *('flips_exact_vs_'+m for m in CONTROLS),
           *('flips_full_vs_'+m for m in CONTROLS),
           'vs_full', 'vs_exact', *('vs_'+m for m in CONTROLS),
           'fixed_vs_full', 'drop_vs_full', 'q2_vs_full', 'mse_vs_full')


def compare(predictions, target):
    full, exact, drop, fixed, learned, q2 = predictions
    flags = predictions[2:] < 0
    def flips(ref):
        changes = (flags != (ref < 0)).astype(float)
        return changes, changes[2]-changes[[0, 1, 3]]
    changed_exact, delta_exact = flips(exact)
    changed_full, delta_full = flips(full)
    def vs(a, b):
        return ((a < 0).astype(float)-(b < 0))*target
    return np.stack([np.ones_like(full), *changed_exact, *changed_full, *delta_exact,
                     *delta_full, *(vs(learned, b) for b in (full, exact, drop, fixed, q2)),
                     *(vs(a, full) for a in (fixed, drop, q2)),
                     (learned-target)**2-(full-target)**2], axis=-1).mean(0)


def aggregate(n, record):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        np.add.at(result, (dest[:, 0], dest[:, 2]), compare(*terms))
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records):
    data = np.concatenate([aggregate(n, r) for n, r in records])
    write_report(out, contrasts(data), METRICS)


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with open(sys.argv[2], 'w') as out:
        amplitude = train(out, scales, levels, training)
    with Pool(4) as pool:
        report(sys.stdout, dataset(pool, scales, levels, training, amplitude))
