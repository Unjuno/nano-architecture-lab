"""Test where to spend the eight amplitude bits of a fixed-size history."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from block_amplitude import (AGES, BLOCK, COUNT, LENGTH, OLD, PATTERNS, RHOS, SEEDS,
                             WINDOW, calibrate, check_levels, collect, contrasts, dataset,
                             decode, encode, evaluate, histories, pack, read_scales,
                             read_tables, unpack, write_report)

TEST = range(77600, 78624)
MODES = ('full', 'exact', 'shared', 'uniform', 'early', 'recent')


def read_levels(stream):
    row, = csv.DictReader(stream)
    return tuple(float(row[key]) for key in ('shared', 'low', 'high'))


def encode_half(old, levels, recent):
    _, low, high = levels
    start = WINDOW//2 if recent else 0
    half = old[..., start:start+WINDOW//2]
    averages = np.abs(half).reshape(*half.shape[:-1], 8, BLOCK//2).mean(-1)
    flags = np.packbits(averages > (low+high)/2, axis=-1, bitorder='little')
    return np.concatenate([pack(old, 1), flags], axis=-1)


def decode_half(payload, levels, recent):
    if payload.dtype != np.uint8 or payload.shape[-1] != WINDOW//8+1:
        raise ValueError('expected 24 sign bytes and one amplitude byte')
    shared, low, high = levels
    signs = 2*unpack(payload[..., :-1], 1)
    flags = np.unpackbits(payload[..., -1:], axis=-1, bitorder='little')
    amplitudes = np.full_like(signs, shared)
    start = WINDOW//2 if recent else 0
    amplitudes[..., start:start+WINDOW//2] = np.repeat(np.where(flags, high, low), BLOCK//2, axis=-1)
    return signs*amplitudes


def variants(corr, codebook):
    full, exact, drop = histories(corr, (LENGTH, 2*WINDOW, WINDOW))
    shared, uniform, early, recent = (drop.copy() for _ in range(4))
    old = corr[:, OLD]
    payload = encode(old, codebook)
    shared[:, OLD] = unpack(payload[:, :-1], 1)*(2*codebook[0])
    uniform[:, OLD] = decode(payload, codebook)
    for side, result in [(False, early), (True, recent)]:
        result[:, OLD] = decode_half(encode_half(old, codebook, side), codebook, side)
    return np.stack([full, exact, shared, uniform, early, recent])


def simulate(keys, values, weights, local, gain, corr, *, codebook):
    return evaluate(keys, values, weights, local, gain, corr, variants(corr, codebook))


METRICS = ('active', *('changed_exact_'+m for m in MODES[2:]),
           *('flips_vs_'+m for m in MODES[2:-1]), *('vs_'+m for m in MODES[:-1]),
           *('mse_'+m for m in MODES[2:]), *('mse_vs_'+m for m in MODES[2:-1]),
           'uniform_vs_full', 'early_vs_full', 'uniform_vs_shared')


def compare(pred, target, reconstruction):
    full, exact, shared, uniform, early, recent = pred
    flips = ((pred[2:] < 0) != (exact < 0)).astype(float)
    def vs(a, b):
        return ((a < 0).astype(float)-(b < 0))*target
    draws = np.stack([np.ones_like(full), *flips, *(flips[-1]-flips[:-1]),
                      *(vs(recent, b) for b in pred[:-1])], axis=-1).mean(0)
    return np.column_stack([draws, reconstruction.T, (reconstruction[-1]-reconstruction[:-1]).T,
                            vs(uniform, full).mean(0), vs(early, full).mean(0),
                            vs(uniform, shared).mean(0)])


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
    with open(sys.argv[2]) as stream:
        codebook = read_levels(stream)
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        report(sys.stdout, dataset(pool, scales, levels, training, codebook, TEST, simulate))
