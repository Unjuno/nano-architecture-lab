"""Keep the recurrent state intact while truncating cosine history in the projector."""
import sys
from multiprocessing import Pool

import numpy as np

from centered_read import loss_terms
from linear_read import (AGES, COUNT, PATTERNS, RHOS, SEEDS, calibrate, check_levels,
                         collect, contrasts, gap, project, read_scales, read_tables,
                         replay, sample, state_moments, write_report)
from readout_strength import KEEP, LENGTH

TEST = range(71000, 72024)
WIDTHS = (0, KEEP, 2*KEEP, 4*KEEP, LENGTH)


def histories(corr, widths=WIDTHS):
    """Retain exactly the last width transitions, counting the anchor transition."""
    counts = np.asarray(widths)
    if np.any((counts < 0) | (counts > corr.shape[-1])):
        raise ValueError('invalid history length')
    age = np.arange(corr.shape[-1], 0, -1)
    return np.where(age <= counts[:, None, None], corr[None], 0.)


def simulate(keys, values, weights, local, gain, corr):
    return evaluate(keys, values, weights, local, gain, corr, WIDTHS,
                    [(i, i) for i in range(len(WIDTHS))])


def evaluate(keys, values, weights, local, gain, corr, widths, pairs):
    """Each pair indexes the history for the state moment C, then the cross moment h."""
    return evaluate_histories(keys, values, weights, local, gain, histories(corr, widths), pairs)


def evaluate_histories(keys, values, weights, local, gain, inputs, pairs, *, with_terms=False):
    """Replay once and vary only the cosine sequences used for projection."""
    gate, power, signal = replay(keys, values)
    n = gate.shape[1]
    anchor = np.zeros((len(keys), 1, 16))
    anchor[:, 0, 0] = 1.
    anchored = np.concatenate([anchor, keys], axis=1)
    w, cross, cov = state_moments(anchored, inputs)
    state = w.swapaxes(-1, -2) @ values
    reads = keys[:, :n] @ state
    read_power = (reads**2).sum(-1)+.03**2
    np.testing.assert_allclose(read_power, power, atol=1e-12, rtol=1e-12)
    predictions = []
    for i, j in pairs:
        estimate = project(state, cross[j, :, 1:n+1], cov[i])
        dot = (reads*estimate).sum(-1)
        predictions.append(gap(gate, weights, local, gain, read_power, dot)[0])
    if with_terms:
        linear, q, _, _ = loss_terms(gate, weights, local, gain, power, signal)
        return np.stack(predictions), linear, q
    target = gap(gate, weights, local, gain, power, signal)[0]
    return np.stack(predictions), target


def draw(seeds, scales, levels, training):
    return sample(seeds, scales, levels, training, simulate, with_corr=True)


def dataset(pool, scales, levels, training, seeds=TEST):
    chunks = [seeds[i:i+6] for i in range(0, len(seeds), 6)]
    records = pool.starmap(draw, [(s, scales, levels, training) for s in chunks])
    return [(len(s), r) for s, r in zip(chunks, records, strict=True)]


FIELDS = ('active', 'strong', 'changed_full', 'changed_zero', 'vs_full', 'vs_zero',
          'mse_vs_full', 'mse_vs_zero', 'regret')
METRICS = tuple(f'w{width}_{key}' for width in WIDTHS for key in FIELDS)


def compare(predictions, target):
    flag = predictions < 0
    def loss(other):
        return (flag.astype(float)-(other < 0))*target
    def mse(other):
        return (predictions-target)**2-(other-target)**2
    zero, full = predictions[0], predictions[-1]
    return np.stack([np.ones_like(predictions), flag, flag != flag[-1], flag != flag[0],
                     loss(full), loss(zero), mse(full), mse(zero), loss(target)],
                    axis=-1).mean(1)


def aggregate(n, record):
    result = np.zeros((n, len(PATTERNS), len(WIDTHS), len(FIELDS)))
    if record is not None:
        dest, terms = record
        np.add.at(result, (dest[:, 0], dest[:, 2]), compare(*terms).transpose(1, 0, 2))
    return result.reshape(n, len(PATTERNS), -1)/(COUNT*len(RHOS)*len(AGES))


def report(out, records):
    data = np.concatenate([aggregate(n, r) for n, r in records])
    write_report(out, contrasts(data), METRICS)


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        report(sys.stdout, dataset(pool, scales, levels, training))
