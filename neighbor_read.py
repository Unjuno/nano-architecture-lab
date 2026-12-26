"""Use the projection residual against an adjacent key read to choose output strength."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from conditional_gate import columns
from readout_strength import (AGES, COUNT, KEEP, LENGTH, PATTERNS, RHOS, SEEDS, calibrate,
                              check_levels, collect, fractions, intervals, power_score,
                              read_scales, read_tables, replay, sample, sums)

TEST = range(56900, 57412)


def residual(keys, reads, offset):
    """Unit-reference response along the part of the key orthogonal to a neighbor."""
    n = LENGTH-KEEP-1
    idx = np.arange(n)
    if offset not in (-1, 1):
        raise ValueError('neighbor must be adjacent')
    adjacent = idx+offset
    adjacent[0] = 1  # no previous non-anchor key for the first read
    rho = (keys[:, :n]*keys[:, adjacent]).sum(-1)
    if np.any(abs(rho) >= 1):
        raise ValueError('collinear neighboring keys')
    x = reads[:, :, :n]
    y = x-rho[None, ..., None]*reads[:, :, adjacent]
    return (x*y).sum(-1)/(1-rho**2)


def predictors(keys, reads, gate, weights, local, gain):
    power = (reads[:, :, :gate.shape[1]]**2).sum(-1)
    base = power_score(power, gate, weights, local, gain)
    def adjustment(offset):
        centered = residual(keys, reads, offset)-1
        return (weights*gain*sums(gate[None]**2*centered)).sum(-1)*(1.5/LENGTH)
    return base, base-adjustment(1), base-adjustment(-1)


def simulate(keys, values, weights, local, gain):
    gate, power, signal = replay(keys, values)
    anchor = np.zeros((len(keys), 1, 16))
    anchor[:, 0, 0] = 1.
    w = columns(np.concatenate([anchor, keys], axis=1))
    reads = keys @ (w.swapaxes(-1, -2) @ values)
    np.testing.assert_allclose((reads[:, :, :gate.shape[1]]**2).sum(-1),
                               power-.03**2, atol=1e-12, rtol=1e-12)
    scores = predictors(keys, reads, gate, weights, local, gain)
    a = sums(gate[None]**2*power)/LENGTH
    b = sums(gate[None]*signal)/LENGTH
    linear, q, _, full = fractions(weights, local, gain, a, b)
    return (*scores, linear, q, full)


FIELDS = ('active', 'strong', 'disagree', 'changed', 'vs_swap', 'vs_power', 'vs_prev',
          'vs_full', 'vs_none', 'swap_power', 'swap_signal')


def compare(base, forward, backward, linear, q, full):
    if forward.shape[0] != 2:
        raise ValueError('expected paired draws')
    strong = 1.5*linear+2.25*q
    weak = .75*linear+.75**2*q
    def loss(score):
        return np.where(score < 0, strong, weak)
    flag = forward < 0
    chosen = loss(forward)
    swap = chosen-loss(forward[::-1])
    change = chosen-loss(base)
    # Within a pair the unit reference cancels. For a change of policy it need
    # not cancel, so use only the paired difference for the physical decomposition.
    swap_power = (flag.astype(float)-flag[::-1])*base
    return np.stack([np.ones_like(full), flag, flag != flag[::-1], flag != (base < 0),
                     swap, change, chosen-loss(backward), chosen-full, chosen, swap_power,
                     swap-swap_power], axis=-1).mean(0)


def aggregate(n, records):
    result = np.zeros((n, 2, len(PATTERNS), len(AGES), len(FIELDS)))
    if records is not None:
        dest, terms = records
        np.add.at(result, tuple(dest.T), compare(*terms))
    return result/COUNT


def report(out, y):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['before', 'after', 'pattern', 'age', *FIELDS, *[f+'_se' for f in FIELDS],
                     *[f+s for f in FIELDS[4:] for s in ('_lower', '_upper')]])
    both = np.concatenate([y, y.mean(1, keepdims=True)], axis=1)
    grouped = np.concatenate([both, both.mean(3, keepdims=True)], axis=3)
    data = grouped.reshape(len(y), -1, len(FIELDS))
    bounds = intervals(data[..., 4:].reshape(len(y), -1))[:, :2].reshape(data.shape[1], -1)
    stats = np.column_stack([data.mean(0), data.std(0, ddof=1)/np.sqrt(len(y)), bounds])
    labels = [(a, b, p, age) for a, b in (RHOS, RHOS[::-1], ('both', 'both'))
              for p in PATTERNS for age in (*AGES, 'all')]
    for label, row in zip(labels, stats, strict=True):
        writer.writerow([*label, *[f'{v:.12g}' for v in row]])


def run(out, scales, levels, training, seeds=TEST):
    check_levels(levels)
    batches = [seeds[i:i+6] for i in range(0, len(seeds), 6)]
    with Pool(4) as pool:
        records = pool.starmap(sample, [(s, scales, levels, training, simulate) for s in batches])
    report(out, np.concatenate([aggregate(len(s), r) for s, r in zip(batches, records, strict=True)]))


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    run(sys.stdout, scales, levels, training)
