"""Compare reachable decision gains when adding a second readout path."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from centered_read import loss_terms
from amplitude_layout import MODES, dataset, read_levels, variants
from linear_read import (AGES, COUNT, PATTERNS, RHOS, SEEDS, calibrate, check_levels,
                         coefficient, collect, conditional_scores, contrasts, gap, predictions,
                         predictors, project, read_scales, read_tables, replay, state_moments,
                         write_report)

TEST = range(83000, 84024)
ROUTES = ('recent', 'neighbor', 'matched')


def simulate(keys, values, weights, local, gain, corr, *, codebook, with_loss=False):
    levels, beta = codebook
    inputs = variants(corr, levels)[[MODES.index(k) for k in ('early', 'recent', 'full')]]
    gate, power, signal = replay(keys, values)
    n = gate.shape[1]
    anchor = np.zeros((len(keys), 1, 16))
    anchor[:, 0, 0] = 1.
    anchored = np.concatenate([anchor, keys], axis=1)
    w, cross, cov = state_moments(anchored, inputs)
    state = w.swapaxes(-1, -2) @ values
    reads = keys @ state
    read_power = (reads[:, :, :n]**2).sum(-1)+.03**2
    np.testing.assert_allclose(read_power, power, atol=1e-12, rtol=1e-12)
    def projected(i):
        estimate = project(state, cross[i, :, 1:n+1], cov[i])
        dot = (reads[:, :, :n]*estimate).sum(-1)
        return gap(gate, weights, local, gain, read_power, dot)[0]
    base, forward, _ = predictors(keys, reads, gate, weights, local, gain)
    expected_power = np.einsum('gbti,bti->gbt', anchored @ cov, anchored)
    expected_dot = np.einsum('gbti,bti->gbt', cross, anchored)
    def adjacent(i):
        means = conditional_scores(anchored, gate, weights, local, gain,
                                   expected_power[i:i+1], expected_dot[i:i+1], cov[i:i+1])
        return predictions(beta, base, forward, *means)[1]
    scores = np.stack([projected(0), projected(1), adjacent(2), adjacent(0)])
    if with_loss:
        linear, q, _, _ = loss_terms(gate, weights, local, gain, power, signal)
        return scores, linear, q
    return scores, gap(gate, weights, local, gain, power, signal)[0]


FIELDS = ('split', 'gain', 'cost', 'alternative', 'average', 'base_sq', 'other_sq', 'product')
DIFFS = ('split', 'gain', 'average')
METRICS = ('active', 'base_regret', *(r+'_'+f for r in ROUTES for f in FIELDS),
           *(r+'_minus_recent_'+f for r in ROUTES[1:] for f in DIFFS))


def compare(scores, target):
    base, others = scores[0], scores[1:]
    flag = base < 0
    regret = (flag.astype(float)-(target < 0))*target
    columns = [np.ones_like(base), regret]
    rows = []
    for other in others:
        delta = ((other < 0).astype(float)-flag)*target
        average = ((base+other < 0).astype(float)-flag)*target
        e, r = base-target, other-target
        row = ((other < 0) != flag, np.maximum(-delta, 0.), np.maximum(delta, 0.),
               delta, average, e*e, r*r, e*r)
        rows.append(row)
        columns.extend(row)
    for row in rows[1:]:
        for f in DIFFS:
            i = FIELDS.index(f)
            columns.append(row[i].astype(float)-rows[0][i])
    return np.stack(columns, axis=-1).mean(0)


def aggregate(n, record):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        np.add.at(result, (dest[:, 0], dest[:, 2]), compare(*terms))
    return result/(COUNT*len(RHOS)*len(AGES))


def cosines(moments):
    aa, bb, ab = np.moveaxis(moments, -1, 0)
    if np.any(aa <= 0) or np.any(bb <= 0):
        raise ValueError('undefined residual cosine')
    return ab/np.sqrt(aa*bb)


def overlap(out, data, draws=20000):
    n = len(data)
    ids = [[METRICS.index(r+'_'+f) for f in ('base_sq', 'other_sq', 'product')]
           for r in ROUTES]
    moments = data[..., ids]
    rng = np.random.default_rng(70506)
    counts = rng.multinomial(n, np.full(n, 1/n), size=draws)
    boot = (counts @ moments.reshape(n, -1)).reshape(draws, *moments.shape[1:])
    def measures(m):
        c = cosines(m)
        return np.concatenate([c, c[..., 1:]-c[..., :1]], axis=-1)
    values = measures(moments.sum(0))
    bounds = np.quantile(measures(boot), [.025, .975], axis=0)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['pattern', 'contrast', 'cosine_or_difference', 'lower', 'upper'])
    for i, pattern in enumerate(PATTERNS):
        for j, key in enumerate((*ROUTES, *(r+'_minus_recent' for r in ROUTES[1:]))):
            writer.writerow([pattern, key, values[i, j], *bounds[:, i, j]])


def report(out, residuals, records):
    data = np.concatenate([aggregate(n, r) for n, r in records])
    overlap(residuals, data)
    write_report(out, contrasts(data), METRICS)


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    with open(sys.argv[2]) as stream:
        codebook = read_levels(stream)
    with open(sys.argv[3]) as stream:
        beta = coefficient(stream)
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        records = dataset(pool, scales, levels, training, (codebook, beta), TEST, simulate)
    with open(sys.argv[4], 'w') as out:
        report(sys.stdout, out, records)
