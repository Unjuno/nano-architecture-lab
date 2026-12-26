"""Add one byte of local amplitude choices to the 192-bit sign history."""
import csv
import sys
from functools import partial
from multiprocessing import Pool

import numpy as np

from sign_history import (AGES, COUNT, LENGTH, OLD, PATTERNS, RHOS, SEEDS, TRAIN, WINDOW,
                          calibrate, candidates, check_levels, collect, contrasts,
                          evaluate_histories, histories, pack, read_scales, read_tables,
                          sample, unpack, write_report)

TEST = range(76400, 77424)
BLOCK = 24
MODES = ('full', 'exact', 'shared', 'local', 'rotated', 'q2')


def magnitudes(old):
    return np.abs(old).reshape(*old.shape[:-1], WINDOW//BLOCK, BLOCK).mean(-1)


def fit(old):
    """Find the global two-center squared-error solution by sorted prefix sums."""
    x = np.sort(magnitudes(old).ravel())
    cuts = np.flatnonzero(np.diff(x) > 0)+1
    if not len(cuts):
        raise ValueError('need two distinct block magnitudes')
    sums = np.cumsum(x)
    left = sums[cuts-1]
    right = sums[-1]-left
    score = left**2/cuts+right**2/(len(x)-cuts)
    i = cuts[np.argmax(score)]
    return x.mean(), x[:i].mean(), x[i:].mean()


def encode(old, levels):
    _, low, high = levels
    flags = magnitudes(old) > (low+high)/2
    selector = np.packbits(flags, axis=-1, bitorder='little')
    return np.concatenate([pack(old, 1), selector], axis=-1)


def decode(payload, levels, *, rotate=False):
    if payload.dtype != np.uint8 or payload.shape[-1] != WINDOW//8+1:
        raise ValueError('expected packed signs and one selector byte')
    signs = 2*unpack(payload[..., :-1], 1)
    flags = np.unpackbits(payload[..., -1:], axis=-1, bitorder='little')
    if rotate:
        flags = np.roll(flags, 4, axis=-1)
    _, low, high = levels
    return signs*np.repeat(np.where(flags, high, low), BLOCK, axis=-1)


def train(out, scales, levels, training, seeds=TRAIN):
    old = np.concatenate([candidates(s, scales, levels, training)[1][:, OLD] for s in seeds])
    codebook = fit(old)
    shared, low, high = codebook
    payload = encode(old, codebook)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['seeds', 'active', 'shared', 'low', 'high', 'threshold', 'high_fraction',
                     'mse_shared', 'mse_local', 'mse_rotated'])
    cut = (low+high)/2
    writer.writerow([len(seeds), len(old), shared, low, high, cut, (magnitudes(old)>cut).mean(),
                     ((abs(old)-shared)**2).mean(),
                     *[((old-decode(payload, codebook, rotate=r))**2).mean() for r in (False, True)]])
    return codebook


def variants(corr, codebook):
    full, exact, drop = histories(corr, (LENGTH, 2*WINDOW, WINDOW))
    shared, local, rotated, q2 = (drop.copy() for _ in range(4))
    old = corr[:, OLD]
    payload = encode(old, codebook)
    shared[:, OLD] = unpack(payload[:, :-1], 1)*(2*codebook[0])
    local[:, OLD] = decode(payload, codebook)
    rotated[:, OLD] = decode(payload, codebook, rotate=True)
    q2[:, OLD] = unpack(pack(old, 2), 2)
    return np.stack([full, exact, shared, local, rotated, q2])


def simulate(keys, values, weights, local, gain, corr, *, codebook):
    inputs = variants(corr, codebook)
    return evaluate(keys, values, weights, local, gain, corr, inputs)


def evaluate(keys, values, weights, local, gain, corr, inputs):
    pred, target = evaluate_histories(keys, values, weights, local, gain, inputs,
                                      [(i, i) for i in range(len(inputs))])
    reconstruction = ((inputs[2:, :, OLD]-corr[:, OLD])**2).mean(-1)
    return pred, target, reconstruction


def draw(seeds, scales, levels, training, codebook, evaluator=simulate):
    return sample(seeds, scales, levels, training, partial(evaluator, codebook=codebook),
                  with_corr=True)


def dataset(pool, scales, levels, training, codebook, seeds=TEST, evaluator=simulate):
    chunks = [seeds[i:i+6] for i in range(0, len(seeds), 6)]
    records = pool.starmap(draw, [(s, scales, levels, training, codebook, evaluator) for s in chunks])
    return [(len(s), r) for s, r in zip(chunks, records, strict=True)]


CONTROLS = ('shared', 'rotated', 'q2')
METRICS = ('active', *('changed_exact_'+m for m in MODES[2:]),
           *('flips_vs_'+m for m in CONTROLS), 'vs_full', 'vs_exact',
           *('vs_'+m for m in CONTROLS), *('mse_'+m for m in MODES[2:]),
           *('mse_vs_'+m for m in CONTROLS), 'shared_vs_full', 'q2_vs_full')


def compare(pred, target, reconstruction):
    full, exact, shared, local, rotated, q2 = pred
    flips = ((pred[2:] < 0) != (exact < 0)).astype(float)
    def vs(a, b):
        return ((a < 0).astype(float)-(b < 0))*target
    draws = np.stack([np.ones_like(full), *flips, *(flips[1]-flips[[0, 2, 3]]),
                      *(vs(local, other) for other in (full, exact, shared, rotated, q2))],
                     axis=-1).mean(0)
    mse = np.concatenate([reconstruction, reconstruction[1]-reconstruction[[0, 2, 3]]])
    return np.column_stack([draws, mse.T, vs(shared, full).mean(0), vs(q2, full).mean(0)])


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
        codebook = train(out, scales, levels, training)
    with Pool(4) as pool:
        report(sys.stdout, dataset(pool, scales, levels, training, codebook))
