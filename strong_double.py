"""Double strong corrections, keeping the base classifier or repricing its endpoints."""
import sys
from multiprocessing import Pool

import numpy as np

from amplitude_layout import (AGES, COUNT, MODES, PATTERNS, RHOS, SEEDS, calibrate, check_levels,
                              collect, contrasts, dataset, read_levels, read_scales, read_tables,
                              variants, write_report)
from centered_read import LENGTH, loss_terms, sums
from linear_read import project, replay, state_moments
from fit_neighbor import losses

TEST = range(92600, 93624)


def check_bounds(local, gain):
    for multiplier in (local, local+2*gain):
        if not np.all((multiplier >= 0) & (multiplier <= 2)):
            raise ValueError('multiplier outside unclipped range')


def gate_windows(gate):
    """Full, first and second window mean squared gates for each pair."""
    cut = gate.shape[-1]//2
    if cut == 0:
        raise ValueError('need at least two gate samples')
    return np.stack([(x**2).mean(-1) for x in (gate, gate[..., :cut], gate[..., cut:])])


def simulate(keys, values, weights, local, gain, corr, *, codebook, with_blocks=False, with_gate=False, with_windows=False, with_estimate=False):
    check_bounds(local, gain)
    inputs = variants(corr, codebook)[[MODES.index('early')]]
    gate, power, signal = replay(keys, values)
    n = gate.shape[1]
    anchor = np.zeros((len(keys), 1, 16))
    anchor[:, 0, 0] = 1.
    w, cross, cov = state_moments(np.concatenate([anchor, keys], axis=1), inputs)
    state = w.swapaxes(-1, -2) @ values
    reads = (keys @ state)[:, :, :n]
    read_power = (reads**2).sum(-1)+.03**2
    np.testing.assert_allclose(read_power, power, atol=1e-12, rtol=1e-12)
    estimate = project(state, cross[0, :, 1:n+1], cov[0])
    dot = (reads*estimate).sum(-1)
    pred, curvature, _, _ = loss_terms(gate, weights, local, gain, read_power, dot)
    if with_blocks:
        a = sums(gate[None]**2*power)/LENGTH
        b = sums(gate[None]*signal)/LENGTH
        terms = pred, curvature, weights, local, gain, a, b
        if with_estimate:
            predicted_b = sums(gate[None]*dot)/LENGTH
            return (*terms, gate_windows(gate), predicted_b)
        if with_windows:
            return (*terms, gate_windows(gate))
        return (*terms, (gate**2).mean(-1)) if with_gate else terms
    linear, q, _, _ = loss_terms(gate, weights, local, gain, power, signal)
    return pred, curvature, linear, q


METRICS = ('active', 'strong', 'vs_previous', 'vs_uniform', 'vs_none', 'vs_swap',
           'swap_changed', 'vs_base', 'previous_vs_base', 'newly_strong',
           'rescore_vs_fixed', 'rescore_vs_previous', 'rescore_vs_uniform',
           'slope_at_two', 'benefit', 'cost')


def compare(pred, curvature, linear, q):
    if len(pred) != 2 or np.any(curvature < 0) or np.any(q < 0):
        raise ValueError('expected paired draws with nonnegative curvature')
    weak_loss, strong_loss = losses(pred, curvature)
    strong = strong_loss < weak_loss
    rescored = pred+2*curvature < 0
    weak, previous = losses(linear, q)
    full = 2*(linear+2*q)
    chosen = strong*full
    delta = strong*(full-previous)
    updated = rescored*full
    return np.stack([np.ones_like(pred), strong, delta, chosen-full, chosen,
                     chosen-strong[::-1]*full, strong != strong[::-1],
                     delta-(~strong)*weak, (~strong)*(-weak), rescored & ~strong,
                     updated-chosen, updated-strong*previous, updated-full,
                     strong*(linear+4*q), np.maximum(-delta, 0.), np.maximum(delta, 0.)],
                    axis=-1).mean(0)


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
