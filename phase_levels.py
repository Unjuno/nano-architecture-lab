"""Decode the same 28 two-bit codes before and after an estimated reversal."""
import argparse
import csv
import sys
from multiprocessing import Pool

import numpy as np

from block_codebook import sample
from block_quantize import CASES, LABELS, decode_scales, encode, unpack
from block_transfer import schedules
from key_codebook import ENDS, RHOS
from minimax_levels import TRAIN
from tail_scale import read_scales

TEST = range(43400, 43432)
BLOCKS = 28


def observations(seed, rho, scales, batch=8):
    x, target, a, b = sample(seed, rho, scales, batch)
    record, _ = encode(x, scales, 'gain', 2)
    codes = unpack(record, 2, BLOCKS)
    uniform3 = decode_scales(x, scales, 'gain', 3)
    control = (uniform3-target)*((uniform3+target)*a-2*b)
    path = schedules(seed, batch, 3)[0]
    last = path.shape[-1]-1-(np.diff(path[:, ::-1]) != 0).argmax(1)
    # Assign a straddling block to the side with more transitions. Ties go before.
    cut = (last+12)//24
    return np.stack([codes, a, b, (2*b-target*a)*target, control,
                     np.broadcast_to(cut[None, :, None], x.shape)], axis=-1)


def collect(rhos, seeds, scales):
    with Pool(4) as pool:
        return np.array([pool.starmap(observations, [(seed, rho, scales) for seed in seeds])
                         for rho in rhos])

RULES = ('shared', 'known', 'fixed', 'shuffled', 'estimated', 'refit', 'age')
FIELDS = ('vs_linear', 'vs_shared', 'vs_known', 'vs_uniform3', 'cut_mae', 'cut_hit')


def estimate(codes):
    """Fit a single mean change to the last ten codes. Prefer the midpoint on ties."""
    x = codes[..., 18:].astype(float)
    sums = x.cumsum(-1)
    # Candidate 28 allows no visible post-change block.
    candidates = np.array([24, 23, 25, 22, 26, 21, 27, 20, 28])
    n = candidates-18
    left = sums[..., n-1]
    right = sums[..., -1:]-left
    explained = left**2/n+right**2/np.maximum(10-n, 1)
    return candidates[np.round(explained, 12).argmax(-1)]


def boundaries(x):
    codes = x[..., 0].astype(int)
    known = x[..., 0, 5].astype(int)
    fixed = np.full_like(known, 24)
    return {'shared': np.full_like(known, BLOCKS), 'known': known, 'fixed': fixed,
            'shuffled': np.roll(known, 1, axis=-1), 'estimated': estimate(codes)}


def fit(x, cut, scales):
    """Weight iid as one condition and each starting direction as half a condition."""
    code = x[..., 0].astype(int)
    index = code+4*(np.arange(BLOCKS) >= cut[..., None])
    w = np.ones_like(code, dtype=float)
    w[..., -1, :, :] = 2
    a, b = [np.bincount(index.ravel(), (w*x[..., i]).ravel(), minlength=8) for i in (1, 2)]
    m = np.divide(b, a, out=np.ones_like(a), where=a > 0)
    return np.clip(m, scales[1], scales[-1]).reshape(2, 4)


def calibrate(out, x, scales):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['method', 'phase', 'm0', 'm1', 'm2', 'm3'])
    cuts = boundaries(x)
    for name in ('shared', 'known', 'estimated', 'fixed'):
        table = fit(x, cuts[name], scales)
        if name == 'shared':
            table[1] = table[0]
        for phase, row in zip(('before', 'after'), table, strict=True):
            writer.writerow([name, phase, *row])


def read_tables(stream):
    return {(r['method'], r['phase']): np.array([float(r[f'm{i}']) for i in range(4)])
            for r in csv.DictReader(stream)}


def results(x, tables):
    cuts = boundaries(x)
    code = x[..., 0].astype(int)
    losses, errors = [], []
    for rule in RULES:
        name = {'refit': 'estimated', 'age': 'fixed'}.get(rule, rule)
        cut = cuts[name]
        book = {'shared': 'shared', 'refit': 'estimated', 'age': 'fixed'}.get(rule, 'known')
        before, after = [tables[book, p] for p in ('before', 'after')]
        m = np.where(np.arange(BLOCKS) < cut[..., None], before[code], after[code])
        loss = (m*m*x[..., 1]-2*m*x[..., 2]+x[..., 3]).sum(-1)
        losses.append(loss.mean(-1))
        errors.append(abs(cut-cuts['known']))
    y = np.array(losses)
    err = np.array(errors)
    control = x[..., 4].sum(-1).mean(-1)
    return np.stack([y, y-y[0], y-y[1], y-control,
                     err.mean(-1), (err == 0).mean(-1)], axis=-1)


def evaluate(out, x, tables):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'before', 'after', 'direction', 'method', *FIELDS,
                     *[f+'_se' for f in FIELDS]])
    for rho, block in zip(RHOS, x, strict=True):
        y = results(block, tables)
        pairs = y[:, :, :-1].reshape(len(RULES), len(block), len(CASES), 2, -1).mean(3)
        scores = np.concatenate([y, pairs], axis=2)
        labels = [(*c, d) for c in CASES for d in ('positive', 'negative')]
        labels += [(*LABELS[-1], 'iid')]+[(*c, 'both') for c in CASES]
        stats = np.concatenate([scores.mean(1), scores.std(1, ddof=1)/np.sqrt(len(block))], axis=-1)
        for name, table in zip(RULES, stats, strict=True):
            for case, row in zip(labels, table, strict=True):
                writer.writerow([rho, *case, name, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--calibration', type=argparse.FileType('r'))
    args = parser.parse_args()
    scales = read_scales(sys.stdin)
    if args.calibration is None:
        calibrate(sys.stdout, collect(ENDS, TRAIN, scales), scales)
    else:
        evaluate(sys.stdout, collect(RHOS, TEST, scales), read_tables(args.calibration))
