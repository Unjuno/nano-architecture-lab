"""Integrate out tangent innovations when scoring output gates at fixed cosines."""
import argparse
import csv
import sys
from multiprocessing import Pool

import numpy as np

from alternating_gate import CASES, SEEDS, STRESS, read_scales, read_tables, schedules
from block_fallback import statistics, sums
from block_quantize import encode, unpack
from block_scale import LENGTH, block_terms
from parity_gate import scores


def columns(keys):
    """The final state equals the sum of column_i times value_i transpose."""
    batch, length, dim = keys.shape
    suffix = np.broadcast_to(np.eye(dim), (batch, dim, dim)).copy()
    w = np.empty_like(keys, dtype=float)
    for i in reversed(range(length)):
        k = keys[:, i]
        w[:, i] = np.einsum('bij,bj->bi', suffix, k)
        suffix -= w[:, i, :, None]*k[:, None, :]
    return w


def state_moments(keys, corr):
    """Return write columns, state-target cross moments and state second moments."""
    if corr.shape[1:] != (len(keys), keys.shape[1]-1):
        raise ValueError('need one cosine per transition, including the first')
    w = columns(keys)
    # Column i of W G, for G_ij the product of all intervening cosines.
    wg = np.empty((len(corr), *w.shape))
    wg[:, :, 0] = w[:, 0]
    for i in range(1, keys.shape[1]):
        wg[:, :, i] = w[:, i]+corr[:, :, i-1, None]*wg[:, :, i-1]
    right = np.zeros_like(wg[:, :, 0])
    for i in reversed(range(keys.shape[1]-1)):
        right = corr[:, :, i, None]*(right+w[:, i+1])
        wg[:, :, i] += right
    cov = wg.swapaxes(-1, -2) @ w
    return w, wg, cov


def expected(keys, corr, *, with_cov=False):
    """Expected squared read norm and target dot for all keys, including anchor."""
    _, wg, cov = state_moments(keys, corr)
    power = np.einsum('gbti,bti->gbt', keys @ cov, keys)
    signal = np.einsum('gbti,bti->gbt', wg, keys)
    if with_cov:
        return power, signal, cov
    return power, signal


def observations(seed, scales, batch=8, rho=.98, *, with_gate=False):
    dots, gate, power, signal, keys, corr = block_terms(
        seed, rho, schedules(seed, batch), batch, with_paths=True)
    g = gate[:-1]
    if (2*g > 1).any():
        raise ValueError('gate clipping would invalidate quadratic')
    np.testing.assert_allclose(dots[:-1], corr[..., 1:], atol=1e-13, rtol=0)
    x = statistics(dots[:-1])[0]
    record, _ = encode(x, scales, 'gain', 2)
    code = unpack(record, 2, x.shape[-1])
    p, s = expected(keys, corr)
    cut = slice(1, 1+g.shape[-1])
    def evaluate(norm, dot):
        a = sums(g*g*norm)/LENGTH
        b = sums(g*dot)/LENGTH
        return np.stack([code, a, b], axis=-1)
    if with_gate:
        return evaluate(p[..., cut]+.03**2, s[..., cut]), g
    return np.stack([evaluate(power[:-1], signal[:-1]),
                     evaluate(power[:-1], s[..., cut]),
                     evaluate(p[..., cut]+.03**2, s[..., cut])])


def trial(seed, scales, levels, batch=8):
    return scores(observations(seed, scales, batch), levels)


def collect(scales, levels, seeds=SEEDS):
    with Pool(4) as pool:
        return np.array(pool.starmap(trial, [(seed, scales, levels) for seed in seeds]))


def run(out, data):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['schedule', 'before', 'after', 'offset', 'contrast', 'estimator',
                     'mean', 'se', 'variance_ratio', 'vs_sample', 'vs_sample_se'])
    pairs = data.reshape(len(data), 3, -1, 2, data.shape[-1]).mean(3)
    rows = np.concatenate([pairs, pairs[:, :, :len(CASES)].mean(2, keepdims=True)], axis=2)
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))
    contrasts = ('distance', 'turn', 'combined', 'combined_vs_distance',
                 'combined_vs_turn', 'combined_vs_shuffled', 'combined_vs_stop')
    for label, row in zip(labels, np.moveaxis(rows, 2, 0), strict=True):
        y = row[:, :, 1:]
        y = np.concatenate([y, (y[:, :, 1]-y[:, :, 0])[..., None]], axis=-1)
        for name, values in zip((*contrasts, 'turn_vs_distance'), y.transpose(2, 1, 0), strict=True):
            ref = values[0]
            variance = ref.var(ddof=1)
            for method, v in zip(('sample', 'signal', 'both'), values, strict=True):
                delta = v-ref
                ratio = v.var(ddof=1)/variance if variance else ''
                writer.writerow([*label, name, method, v.mean(), v.std(ddof=1)/np.sqrt(len(v)),
                                 ratio, delta.mean(), delta.std(ddof=1)/np.sqrt(len(v))])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('table', type=argparse.FileType('r'))
    parser.add_argument('--recheck', action='store_true')
    args = parser.parse_args()
    with args.table as stream:
        levels = read_tables(stream)['shared', 'before']
    seeds = range(45300, 45396) if args.recheck else SEEDS
    run(sys.stdout, collect(read_scales(sys.stdin), levels, seeds))
