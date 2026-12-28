"""Experiment 197. Set a bounded output gate for a marked value at four delays."""
import csv
import sys

import numpy as np

from correlated_power import chain
from lab import step
from marked_read import MarkedMoments, bounded_ratio, dot
from paired_intervals import simultaneous

TEST = range(611000, 619192)
DIM = 16
MARK = 63  # zero-based
LAGS = (1, 8, 32, 128)
LENGTH = MARK+1+max(LAGS)
SIGMA = .03
METHODS = ('state', 'path', 'swap', 'fixed', 'direction', 'oracle')
MEASURES = (*METHODS, 'state_gate', 'path_gate', 'abs_gate_difference')
CONTRASTS = ('state_minus_path', 'state_minus_swap')


def schedules():
    times = np.arange(LENGTH)
    pulse = (MARK < times) & (times <= MARK+60)
    key = np.where(pulse, .93, .98)
    value = np.where(pulse, -.6, .6)
    alpha = np.full(LENGTH, .995)
    beta = np.where(times == MARK, 1., .5)
    return key, value, alpha, beta


def innovations(seeds, stream, shape):
    """Separate streams and seed-local batches make chunk size irrelevant."""
    return np.array([np.random.default_rng([seed, 197, stream]).normal(size=shape)
                     for seed in seeds])


def sample(seeds, key_corr, value_corr, *, dim=DIM, value_dim=DIM, lags=LAGS):
    count = len(seeds)
    length = len(key_corr)
    def directions(stream, corr, width):
        raw = innovations(seeds, stream, (length, width))
        return chain(raw, np.broadcast_to(corr[1:], (count, length-1)))
    keys = directions(0, key_corr, dim)
    values = np.stack([directions(draw, value_corr, value_dim) for draw in (1, 2)])
    noise = np.stack([innovations(seeds, draw, (len(lags), dim, value_dim))
                      for draw in (3, 4)])/np.sqrt(value_dim)
    return keys, values, noise


def score(plan, observed, target):
    """Only scoring and the oracle see the target. The redraw axis is first."""
    if observed.shape[0] != 2 or target.shape != observed.shape[:2]+observed.shape[-1:]:
        raise ValueError('expected two paired redraws and matching target dimensions')
    raw, estimate, gate = plan.estimates(observed)
    path = np.broadcast_to(plan.path_gate, gate.shape)
    oracle = bounded_ratio(dot(raw, target), dot(raw, raw))
    outputs = (gate[..., None]*raw, path[..., None]*raw, gate[::-1, ..., None]*raw,
               raw, estimate, oracle[..., None]*raw)
    losses = [dot(output-target, output-target) for output in outputs]
    return np.stack([*losses, gate, path, abs(gate-gate[::-1])], -1)


def stream(keys, values, noise, corr, alpha, beta, measure, *, mark=MARK, lags=LAGS,
           tracker=MarkedMoments):
    """Read the same clean state at each requested delay without modifying it."""
    count, length, dim = keys.shape
    if (len(set(lags)) != len(lags) or min(lags) < 0 or mark < 0
            or mark+max(lags) >= length):
        raise ValueError('invalid observation times')
    lookup = {mark+delay: i for i, delay in enumerate(lags)}
    state = np.zeros((2*count, dim, values.shape[-1]))
    moments = tracker(count, dim)
    scores = [None]*len(lags)
    for t, key in enumerate(keys.transpose(1, 0, 2)):
        moments.push(key, corr=corr[t], alpha=alpha[t], beta=beta[t], mark=t == mark)
        k = np.tile(key, (2, 1))
        v = values[:, :, t].reshape(2*count, -1)
        state, _ = step(state, k, v, k, alpha=alpha[t], beta=beta[t])
        if t in lookup:
            j = lookup[t]
            scores[j] = measure(moments, state.reshape(2, count, dim, -1), noise[:, :, j],
                                values[:, :, mark])
    return np.stack(scores, axis=1)


def replay(keys, values, noise, corr, alpha, beta, *, mark=MARK, lags=LAGS, sigma=SIGMA,
           scorer=score):
    def measure(moments, state, perturbation, target):
        return scorer(moments.plan(sigma), state+sigma*perturbation, target).mean(0)
    return stream(keys, values, noise, corr, alpha, beta, measure, mark=mark, lags=lags)


def trial(seeds):
    key_corr, value_corr, alpha, beta = schedules()
    return replay(*sample(seeds, key_corr, value_corr), value_corr, alpha, beta)


def report(out, pairs_out, seeds, data):
    if data.shape != (len(seeds), len(LAGS), len(MEASURES)) or not np.isfinite(data).all():
        raise ValueError('expected a complete finite panel')
    mean = data.mean(1)
    delta = mean[:, :1]-mean[:, 1:3]
    estimates, ses, lower, upper, mult = simultaneous(delta, 197)
    pairs = csv.writer(pairs_out, lineterminator='\n')
    pairs.writerow(['seed', *MEASURES, *CONTRASTS])
    pairs.writerows((seed, *row, *diff) for seed, row, diff in zip(seeds, mean, delta, strict=True))
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['lag', 'metric', 'seeds', 'mean', 'se', 'joint_lower', 'joint_upper',
                     'multiplier'])
    for lag, sample_rows in [('all', mean), *zip(LAGS, data.transpose(1, 0, 2), strict=True)]:
        diff = sample_rows[:, :1]-sample_rows[:, 1:3]
        for name, col in zip((*MEASURES, *CONTRASTS), np.column_stack([sample_rows, diff]).T,
                             strict=True):
            if lag == 'all' and name in CONTRASTS:
                j = CONTRASTS.index(name)
                stats = (estimates[j], ses[j], lower[j], upper[j], mult)
            else:
                stats = (col.mean(), col.std(ddof=1)/np.sqrt(len(col)), '', '', '')
            writer.writerow([lag, name, len(seeds), *stats])


if __name__ == '__main__':
    data = np.concatenate([trial(TEST[start:start+128]) for start in range(0, len(TEST), 128)])
    with open(sys.argv[1], 'w', newline='') as pairs_out:
        report(sys.stdout, pairs_out, TEST, data)
