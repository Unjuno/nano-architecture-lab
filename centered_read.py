"""Combine the exact conditional loss gap with centered recurrent readout scores."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from conditional_gate import columns, expected
from fit_neighbor import losses, score
from neighbor_read import (AGES, COUNT, LENGTH, PATTERNS, RHOS, SEEDS, calibrate,
                           check_levels, collect, fractions, intervals, power_score,
                           predictors, read_scales, read_tables, replay, sample, sums)

TEST = range(60700, 61212)


def loss_terms(gate, weights, local, gain, power, signal):
    a = sums(gate[None]**2*power)/LENGTH
    b = sums(gate[None]*signal)/LENGTH
    return fractions(weights, local, gain, a, b)


def gap(gate, weights, local, gain, power, signal):
    linear, q, _, full = loss_terms(gate, weights, local, gain, power, signal)
    weak, strong = losses(linear, q)
    return strong-weak, weak, full


def conditional(anchored, corr, gate, weights, local, gain):
    power, signal, cov = expected(anchored, corr[None], with_cov=True)
    return conditional_scores(anchored, gate, weights, local, gain, power, signal, cov)


def conditional_scores(anchored, gate, weights, local, gain, power, signal, cov):
    n = gate.shape[1]
    keys = anchored[:, 1:]
    x, y = keys[:, :n], keys[:, 1:n+1]
    rho = (x*y).sum(-1)
    if np.any(abs(rho) >= 1):
        raise ValueError('collinear neighboring keys')
    cross = ((x @ cov)*y).sum(-1)
    p = power[:, :, 1:n+1]
    residual = (p-rho*cross)/(1-rho**2)
    base = power_score(p, gate, weights, local, gain)
    adjust = (weights*gain*sums(gate[None]**2*(residual-1))).sum(-1)*(1.5/LENGTH)
    target = gap(gate, weights, local, gain, p+.03**2, signal[:, :, 1:n+1])[0]
    return base, base-adjust, target


def simulate(keys, values, weights, local, gain, corr):
    gate, power, signal = replay(keys, values)
    anchor = np.zeros((len(keys), 1, 16))
    anchor[:, 0, 0] = 1.
    anchored = np.concatenate([anchor, keys], axis=1)
    reads = keys @ (columns(anchored).swapaxes(-1, -2) @ values)
    base, forward, _ = predictors(keys, reads, gate, weights, local, gain)
    means = conditional(anchored, corr, gate, weights, local, gain)
    return base, forward, *means, *gap(gate, weights, local, gain, power, signal)


def dataset(pool, scales, levels, training, seeds=TEST):
    chunks = [seeds[i:i+6] for i in range(0, len(seeds), 6)]
    records = pool.starmap(draw, [(s, scales, levels, training) for s in chunks])
    return [(len(s), r) for s, r in zip(chunks, records, strict=True)]


def draw(seeds, scales, levels, training):
    return sample(seeds, scales, levels, training, simulate, with_corr=True)


FIELDS = ('active', 'strong', 'changed_mean', 'changed_raw', 'changed_power',
          'vs_mean', 'vs_raw', 'vs_power', 'vs_swap', 'vs_full', 'vs_none',
          'mse_vs_mean', 'mse_vs_raw', 'mse_vs_power', 'regret')


def predictions(beta, base, forward, avg_base, avg_forward, mean):
    raw = score(base, forward, beta)
    centered = mean + (raw-score(avg_base, avg_forward, beta))
    return raw, centered


def compare(beta, base, forward, avg_base, avg_forward, mean, target, weak, full):
    raw, centered = predictions(beta, base, forward, avg_base, avg_forward, mean)
    power = mean + (base-avg_base)
    flag = centered < 0
    def vs(other):
        return (flag.astype(float)-(other < 0))*target
    def mse(other):
        return (centered-target)**2-(other-target)**2
    selected = weak+flag*target
    return np.stack([np.ones_like(raw), flag, flag != (mean < 0), flag != (raw < 0),
                     flag != (power < 0), vs(mean), vs(raw), vs(power), vs(centered[::-1]),
                     selected-full, selected, mse(mean), mse(raw), mse(power),
                     vs(target)], axis=-1).mean(0)


def aggregate(n, record, beta):
    result = np.zeros((n, 2, len(PATTERNS), len(AGES), len(FIELDS)))
    if record is not None:
        dest, terms = record
        np.add.at(result, tuple(dest.T), compare(beta, *terms))
    return result/COUNT


def report(out, records, beta):
    data = np.concatenate([aggregate(n, r, beta) for n, r in records]).mean((1, 3))
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['pattern', 'metric', 'mean', 'se', 'lower', 'upper'])
    for p, pattern in enumerate(PATTERNS):
        values = data[:, p]
        bounds = intervals(values)[:, :2]
        for name, v, ci in zip(FIELDS, values.T, bounds, strict=True):
            writer.writerow([pattern, name, v.mean(), v.std(ddof=1)/np.sqrt(len(v)), *ci])


def coefficient(stream):
    beta, = [float(r['beta']) for r in csv.DictReader(stream)
             if r['sample']=='pooled' and r['draws']=='32']
    return beta


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    with open(sys.argv[2]) as stream:
        beta = coefficient(stream)
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        report(sys.stdout, dataset(pool, scales, levels, training), beta)
