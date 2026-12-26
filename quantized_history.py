"""Keep recent cosines exact and pack the preceding window at fixed precision."""
import sys
from multiprocessing import Pool

import numpy as np

from cosine_window import (AGES, COUNT, KEEP, LENGTH, PATTERNS, RHOS, SEEDS, calibrate,
                           check_levels, collect, contrasts, evaluate_histories, histories,
                           read_scales, read_tables, sample, write_report)

TEST = range(73400, 74424)
WINDOW = 2*KEEP
BITS = (1, 2, 4)
MODES = ('full', 'exact', 'drop', *[f'q{b}' for b in BITS])


def pack(values, bits):
    """Uniform bins on [-1,1], earliest symbol in the low bits of each byte."""
    if bits not in BITS or values.shape[-1] != WINDOW:
        raise ValueError('unexpected precision or history length')
    if not np.all(np.abs(values) <= 1):
        raise ValueError('invalid cosine')
    levels = 1 << bits
    codes = np.minimum(np.floor((values+1)*(levels/2)), levels-1).astype(np.uint8)
    groups = codes.reshape(*codes.shape[:-1], WINDOW*bits//8, 8//bits)
    shifts = np.arange(0, 8, bits, dtype=np.uint8)
    return np.bitwise_or.reduce(groups << shifts, axis=-1)


def unpack(packed, bits):
    if bits not in BITS or packed.dtype != np.uint8 or packed.shape[-1]*8 != WINDOW*bits:
        raise ValueError('unexpected packed history')
    shifts = np.arange(0, 8, bits, dtype=np.uint8)
    codes = (packed[..., None] >> shifts) & ((1 << bits)-1)
    return (codes.reshape(*packed.shape[:-1], WINDOW).astype(float)+.5)*(2/(1 << bits))-1


def variants(corr):
    full, exact, drop = histories(corr, (LENGTH, 2*WINDOW, WINDOW))
    old = slice(-2*WINDOW, -WINDOW)
    result = [full, exact, drop]
    for bits in BITS:
        short = drop.copy()
        short[:, old] = unpack(pack(corr[:, old], bits), bits)
        result.append(short)
    return np.stack(result)


def simulate(keys, values, weights, local, gain, corr):
    return evaluate_histories(keys, values, weights, local, gain, variants(corr),
                              [(i, i) for i in range(len(MODES))])


def draw(seeds, scales, levels, training):
    return sample(seeds, scales, levels, training, simulate, with_corr=True)


def dataset(pool, scales, levels, training, seeds=TEST):
    chunks = [seeds[i:i+6] for i in range(0, len(seeds), 6)]
    records = pool.starmap(draw, [(s, scales, levels, training) for s in chunks])
    return [(len(s), r) for s, r in zip(chunks, records, strict=True)]


FIELDS = ('active', 'changed_full', 'changed_exact', 'flips_vs_drop_full',
          'flips_vs_drop_exact', 'vs_full', 'vs_exact', 'vs_drop', 'mse_vs_full')
METRICS = tuple(f'{mode}_{key}' for mode in MODES for key in FIELDS)


def compare(predictions, target):
    flag = predictions < 0
    def flips(i):
        return (flag != flag[i]).astype(float)
    def loss(i):
        return (flag.astype(float)-flag[i])*target
    full, exact = flips(0), flips(1)
    mse = (predictions-target)**2-(predictions[0]-target)**2
    return np.stack([np.ones_like(predictions), full, exact, full-full[2], exact-exact[2],
                     loss(0), loss(1), loss(2), mse], axis=-1).mean(1)


def aggregate(n, record):
    result = np.zeros((n, len(PATTERNS), len(MODES), len(FIELDS)))
    if record is not None:
        dest, terms = record
        np.add.at(result, (dest[:, 0], dest[:, 2]), compare(*terms).transpose(1, 0, 2))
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
