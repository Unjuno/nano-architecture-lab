"""Compare pooled mean and worst-condition objectives for fixed two-bit codes."""
import argparse
import csv
import sys
from multiprocessing import Pool

import numpy as np

from block_codebook import sample
from block_quantize import CASES, LABELS, decode_scales, encode, unpack
from key_codebook import ENDS, RHOS
from tail_scale import read_scales

TRAIN = range(43000, 43064)
TEST = range(43100, 43148)
RECHECK = (.95, .97)


def moments(seed, rho, scales, batch=8):
    """One quadratic per direction. Last column holds the three-bit control."""
    x, target, a, b = sample(seed, rho, scales, batch)
    record, _ = encode(x, scales, 'gain', 2)
    idx = unpack(record, 2, x.shape[-1])
    design = idx[..., None] == np.arange(4)
    def group(z):
        return (z[..., None]*design).sum(2).mean(1)
    uniform3 = decode_scales(x, scales, 'gain', 3)
    def change(m):
        return ((m-target)*((m+target)*a-2*b)).sum(-1).mean(1)
    return np.column_stack([group(a), group(b), change(0.), change(uniform3)])


def collect(rhos, seeds, scales):
    with Pool(4) as pool:
        return np.array([pool.starmap(moments, [(seed, rho, scales) for seed in seeds])
                         for rho in rhos])


def paired(x):
    """Collapse the two initial signs, preserving the independent-value group."""
    shape = (*x.shape[:-2], len(CASES), 2, x.shape[-1])
    return np.concatenate([x[..., :-1, :].reshape(shape).mean(-2), x[..., -1:, :]], axis=-2)


def risk(x, m):
    return x[..., :4] @ (m*m) - 2*(x[..., 4:8] @ m) + x[..., 8]


def optimum(row, bounds):
    a, b = row[:4], row[4:8]
    return np.clip(np.divide(b, a, out=np.ones_like(b), where=a > 0), *bounds)


def minimax(rows, bounds, tolerance=1e-11):
    """Maximize the dual lower bound by transferring weight between two rows."""
    weights = np.full(len(rows), 1./len(rows))
    for _ in range(5000):
        current = weights @ rows
        m = optimum(current, bounds)
        losses = risk(rows, m)
        hi = losses.argmax()
        gap = losses[hi] - weights @ losses
        if gap <= tolerance:
            return m, gap, weights
        lo = np.where(weights > 0, losses, np.inf).argmin()
        direction = rows[hi]-rows[lo]
        left, right = 0., weights[lo]
        # Directional derivative of the optimal weighted loss, including clipping.
        if risk(direction, optimum(current+right*direction, bounds)) < 0:
            for _ in range(40):
                mid = (left+right)/2
                if risk(direction, optimum(current+mid*direction, bounds)) > 0:
                    left = mid
                else:
                    right = mid
        weights[lo] -= right
        weights[hi] += right
    raise RuntimeError('dual gap above tolerance')


def fit(x, scales):
    bounds = (scales[1], scales[-1])
    groups = paired(x).mean(1).reshape(-1, x.shape[-1])
    separate = x.mean(1).reshape(-1, x.shape[-1])
    uniform = np.linspace(*bounds, 4)
    mean = optimum(groups.mean(0), bounds)
    worst, gap, _ = minimax(groups, bounds)
    signed, signed_gap, _ = minimax(separate, bounds)
    return {'uniform2': (uniform, None), 'mean': (mean, None),
            'minimax': (worst, gap), 'sign_minimax': (signed, signed_gap),
            'quarter_mean': (.75*uniform+.25*mean, None),
            'quarter_minimax': (.75*uniform+.25*worst, None)}


def calibrate(out, x, scales):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['method', 'm0', 'm1', 'm2', 'm3', 'train_mean', 'train_max',
                     'train_max_split', 'dual_gap'])
    for name, (m, gap) in fit(x, scales).items():
        losses = risk(paired(x).mean(1), m)
        writer.writerow([name, *m, losses.mean(), losses.max(), risk(x.mean(1), m).max(), gap])


def read_levels(stream):
    result = {r['method']: np.array([float(r[f'm{i}']) for i in range(4)])
              for r in csv.DictReader(stream)}
    if not all(((m >= 0) & (m <= 2)).all() for m in result.values()):
        raise ValueError('invalid multiplier')
    return result


def evaluate(out, x, tables, split=False, rhos=RHOS):
    writer = csv.writer(out, lineterminator='\n')
    fields = ('vs_linear', 'vs_uniform2', 'vs_mean', 'vs_uniform3')
    writer.writerow(['rho', 'before', 'after', 'direction', 'method', *fields,
                     *[f+'_se' for f in fields]])
    blocks = x if split else paired(x)
    labels = [(*c, d) for c in CASES for d in (('positive', 'negative') if split else ('both',))]
    labels.append((*LABELS[-1], 'iid'))
    for rho, block in zip(rhos, blocks, strict=True):
        losses = {name: risk(block, m) for name, m in tables.items()}
        losses['uniform3'] = block[..., 9]
        for name, y in losses.items():
            scores = np.stack([y, y-losses['uniform2'], y-losses['mean'], y-losses['uniform3']], axis=-1)
            stats = np.concatenate([scores.mean(0), scores.std(0, ddof=1)/np.sqrt(len(y))], axis=1)
            for case, row in zip(labels, stats, strict=True):
                writer.writerow([rho, *case, name, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--calibration', type=argparse.FileType('r'))
    parser.add_argument('--recheck', action='store_true')
    parser.add_argument('--split', type=argparse.FileType('w'))
    args = parser.parse_args()
    selection = read_scales(sys.stdin)
    if args.calibration is None:
        calibrate(sys.stdout, collect(ENDS, TRAIN, selection), selection)
    else:
        tables = read_levels(args.calibration)
        rhos, seeds = (RECHECK, range(43300, 43364)) if args.recheck else (RHOS, TEST)
        test = collect(rhos, seeds, selection)
        evaluate(sys.stdout, test, tables, rhos=rhos)
        if args.split:
            evaluate(args.split, test, tables, split=True, rhos=rhos)
