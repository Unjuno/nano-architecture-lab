"""Predict target vectors by linear projection onto the final recurrent state."""
import sys
from multiprocessing import Pool

import numpy as np

from centered_read import (AGES, COUNT, PATTERNS, RHOS, SEEDS, calibrate, check_levels,
                           coefficient, collect, conditional_scores, gap, predictions,
                           predictors, read_scales, read_tables, replay, sample)
from conditional_gate import state_moments
from replicate_read import contrasts, write_report

TEST = range(66800, 67824)


def project(state, cross, cov, *, with_rank=False):
    """For each target i, solve C a_i = E[S v_i], then predict a_i^T S."""
    eigen, basis = np.linalg.eigh((cov+cov.swapaxes(-1, -2))/2)
    keep = eigen > 1e-12*eigen[..., -1:]
    inverse = np.divide(1., eigen, out=np.zeros_like(eigen), where=keep)
    estimate = ((cross @ basis)*inverse[..., None, :]) @ (basis.swapaxes(-1, -2) @ state)
    if with_rank:
        return estimate, keep.sum(-1)
    return estimate


def simulate(keys, values, weights, local, gain, corr):
    gate, power, signal = replay(keys, values)
    n = gate.shape[1]
    anchor = np.zeros((len(keys), 1, 16))
    anchor[:, 0, 0] = 1.
    anchored = np.concatenate([anchor, keys], axis=1)
    w, cross, cov = state_moments(anchored, corr[None])
    state = w.swapaxes(-1, -2) @ values
    reads = keys @ state
    estimate, rank = project(state, cross[:, :, 1:n+1], cov, with_rank=True)
    predicted_dot = (reads[:, :, :n]*estimate).sum(-1)
    read_power = (reads[:, :, :n]**2).sum(-1)+.03**2
    np.testing.assert_allclose(read_power, power, atol=1e-12, rtol=1e-12)
    predicted = gap(gate, weights, local, gain, read_power, predicted_dot)[0]
    expected_power = np.einsum('gbti,bti->gbt', anchored @ cov, anchored)
    expected_dot = np.einsum('gbti,bti->gbt', cross, anchored)
    means = conditional_scores(anchored, gate, weights, local, gain, expected_power,
                               expected_dot, cov)
    base, forward, _ = predictors(keys, reads, gate, weights, local, gain)
    # Realized targets are used only for evaluation.
    target = gap(gate, weights, local, gain, power, signal)[0]
    vector_delta = ((estimate**2).sum(-1)-2*(estimate*values[:, :, 1:n+1]).sum(-1)).mean(-1)
    dot_delta = ((predicted_dot-signal)**2-(expected_dot[:, :, 1:n+1]-signal)**2).mean(-1)
    return base, forward, *means, target, predicted, vector_delta, dot_delta, rank


def draw(seeds, scales, levels, training):
    return sample(seeds, scales, levels, training, simulate, with_corr=True)


def dataset(pool, scales, levels, training, seeds=TEST):
    chunks = [seeds[i:i+6] for i in range(0, len(seeds), 6)]
    records = pool.starmap(draw, [(s, scales, levels, training) for s in chunks])
    return [(len(s), r) for s, r in zip(chunks, records, strict=True)]


CONTROLS = ('mean', 'neighbor', 'power', 'signal')
METRICS = ('active', 'strong', *('changed_'+k for k in CONTROLS),
           *('vs_'+k for k in CONTROLS), 'vs_swap', 'regret',
           *('mse_vs_'+k for k in CONTROLS), 'vector_vs_zero', 'dot_vs_mean', 'rank', 'deficient')


def compare(beta, base, forward, avg_base, avg_forward, mean, target, pred, vector, dot, rank):
    _, neighbor = predictions(beta, base, forward, avg_base, avg_forward, mean)
    # Add only realized power, or retain only the predicted signal deviation.
    change = base-avg_base
    controls = (mean, neighbor, mean+change, pred-change)
    flag = pred < 0
    def vs(other):
        return (flag.astype(float)-(other < 0))*target
    def mse(other):
        return (pred-target)**2-(other-target)**2
    rank = np.broadcast_to(rank, pred.shape)
    return np.stack([np.ones_like(pred), flag, *(flag != (c < 0) for c in controls),
                     *(vs(c) for c in controls), vs(pred[::-1]), vs(target),
                     *(mse(c) for c in controls), vector, dot, rank, rank < 16], axis=-1).mean(0)


def aggregate(n, record, beta):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        np.add.at(result, (dest[:, 0], dest[:, 2]), compare(beta, *terms))
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records, beta):
    data = np.concatenate([aggregate(n, r, beta) for n, r in records])
    write_report(out, contrasts(data), METRICS)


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
