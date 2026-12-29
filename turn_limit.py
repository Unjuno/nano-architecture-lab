"""Experiment 233. Control the part of an adaptive write orthogonal to both keys."""
import sys

import numpy as np

from bounded_write import limit_turn
from guarded_sequence import ALPHA, ANGLES, CORRS, LAGS, archive_error, series
from guarded_write import metric, optimal
from key_history import KeyHistory
from lab import write_with_prediction
from seed_report import report

TEST = range(1140300, 1144396)
MODES = 'MLRIT'
FIELDS = ('new', 'old', 'joint', 'prefix', 'size', 'pre', 'mark')
RHO = .9975
CONTRASTS = {1: ('joint',), 128: ('joint', 'new', 'old', 'size', 'pre')}


def choices(states, k, m, history):
    """M, L and R all use their own pre-write state. I and T use keys alone."""
    n, _, d, p = states.shape
    raw = optimal(k.repeat(3, axis=0), m.repeat(3, axis=0),
                  metric(states[:, :3].reshape(-1, d, p))).reshape(n, 3, d)
    limited = limit_turn(k, m, raw[:, 1], alpha=ALPHA, rho=RHO)
    radial = limit_turn(k, m, raw[:, 2], alpha=ALPHA, rho=ALPHA)
    selected = np.stack([raw[:, 0], limited.direction, radial.direction,
                         optimal(k, m), optimal(k, m, history.cost())], 1)
    if not (np.abs(np.sum((selected[:, :3]-raw)*k[:, None], 2)) < 1.e-11).all():
        raise ArithmeticError('the current read response changed')
    if not (np.sum(selected**2, 2) <= 16.+1.e-10).all():
        raise ArithmeticError('direction norm limit violated')
    return selected


def panel(keys, values):
    n, _, d = keys.shape
    initial = np.zeros((n, d, values.shape[-1]))
    for t in range(64):
        initial = write_with_prediction(initial, keys[:, t], values[:, t],
                                        alpha=ALPHA, beta=1. if t == 63 else .5)[0]
    anchor = keys[:, 63]
    prefix = history = KeyHistory.collect(keys[:, :63])
    original = cross = keys[:, :63].swapaxes(1, 2) @ values[:, :63]
    states = np.broadcast_to(initial[:, None], (n, len(MODES), *initial.shape[1:]))
    records = []
    for t in range(64, 192):
        k, v = keys[:, t], values[:, t]
        lag = t-63
        z = choices(states, k, anchor, history)
        prior = ALPHA*states
        residual = v[:, None]-np.einsum('nd,nmdp->nmp', k, prior)
        states = prior+z[..., None]*residual[:, :, None]
        mark = np.einsum('nd,nmdp->nmp', anchor, states)/ALPHA**lag
        protected = np.sum((mark-values[:, 63:64])**2, 2)
        if not (protected < 1.e-20).all():
            raise ArithmeticError('marked value changed')
        if lag in LAGS:
            new = np.sum((np.einsum('nd,nmdp->nmp', k, states)-v[:, None])**2, 2)
            if lag == 1 and not (np.ptp(new[:, :3], axis=1) < 1.e-11).all():
                raise ArithmeticError('first write response depends on turn')
            old = archive_error(states, history, cross)
            base = archive_error(states, prefix, original)
            size = np.sum(states*states, axis=(2, 3))
            pre = np.sum(residual*residual, axis=2)
            records.append(np.stack([new, old, new+old, base, size, pre, protected], 2))
        history = history.append(k)
        cross = cross+k[..., None]*v[:, None]
    return np.stack(records, 1)


def trial(seeds):
    keys = [np.tile(series(seeds, 0, 16, a), (2, 1, 1)) for a in ANGLES]
    values = [np.concatenate([series(seeds, i, 32, r) for i in (1, 2)]) for r in CORRS]
    cells = [np.mean(np.split(panel(k, v), 2), 0) for k in keys for v in values]
    return np.stack(cells, 1)


def metrics(data):
    if data.shape[1:] != (4, len(LAGS), len(MODES), len(FIELDS)):
        raise ValueError('incomplete clipped sequence panel')
    primary, desc = {}, {}
    for j, (a, r) in enumerate((a, r) for a in ANGLES for r in CORRS):
        for index, lag in enumerate(LAGS):
            tag = f'a={a:.2f} r={r:+.1f} lag={lag}'
            for k, mode in enumerate(MODES):
                for l, field in enumerate(FIELDS):
                    desc[tag+' '+mode, field] = data[:, j, index, k, l]
            for field in CONTRASTS.get(lag, ()):
                for mode in 'MRIT':
                    primary[f'{tag} {field} {mode}_minus_L'] = (
                        desc[tag+' '+mode, field]-desc[tag+' L', field])
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(batches)), rng_seed=233, count_repeats=True)
