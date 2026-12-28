"""Experiment 215. Correct the measured loss of alignment with the last written value."""
import sys

import numpy as np

from aligned_cosine import measurements, projected_value
from correlated_power import chain
from empirical_read import system
from energy_read import compact_read
from lab import write_with_prediction
from marked_gate import DIM, LAGS, LENGTH, MARK, SIGMA, innovations, schedules
from seed_report import report
from single_trace import SingleTrace
from trace_gates import gate_schedule
from trace_read import dot, read
from value_dimension import draw

TEST = range(923000, 931192)
WIDTHS = (4, 16, 64, 256)
WRITES = (.5, 1.)
METHODS = ('R', 'I', 'K', 'X', 'H')
PROXY_FIELDS = ('M_R', 'M_I', 'M_K', 'M_X', 'raw_R', 'raw_K', 'theory_R', 'theory_K',
                'abs_alignment', 'negative', 'I_clipped', 'K_clipped', 'X_clipped', 'missing')
FIELDS = (*(f'{method}_{name}' for method in ('E', 'Z') for name in METHODS),
          *(f'Q_{name}' for name in METHODS[:-1]))


def decisions(value, prediction, key, projected, alpha):
    """Only X uses the opposite draw, and only to compute the gain."""
    w, a, slope, length = measurements(value, prediction, key, projected, alpha)
    inverse = np.divide(w, a, out=np.zeros_like(w), where=a != 0.)
    raw = np.stack([w, inverse, slope*w, slope[::-1]*w], -1)
    return raw, a, slope, length


def proxy_score(raw, a, slope, size, true, width):
    """Clip only after computing the pre-clip theoretical controls."""
    variance = (1.-true**2)*(1.-a**2)/(width-1)

    def theory(f):
        return np.where(size == 0., true**2, (f*a-1.)**2*true**2+f*f*variance)

    loss = (np.clip(raw, -1., 1.)-true)**2
    flags = np.abs(raw[..., 1:]) > 1.
    return np.concatenate([loss, (raw[..., [0, 2]]-true)**2, np.stack(
        [theory(1.), theory(slope), np.abs(a), a < 0.], -1), flags, (size == 0.)[..., None]],
        -1).mean(0)


def output_score(observed, queries, target):
    """Read E and Z at all five directions, holding the observed state fixed."""
    e = compact_read(observed[..., None, :, :], queries).output
    gram, eta = system(observed)
    matrix = gram+np.where(eta > 0., eta, 1.)[..., None, None]*np.eye(gram.shape[-1])
    coeff = np.linalg.solve(matrix, queries.swapaxes(-1, -2)).swapaxes(-1, -2)
    unbounded = read(observed[..., None, :, :], coeff)
    z = unbounded/np.maximum(1., np.linalg.norm(unbounded, axis=-1, keepdims=True))
    delta = np.concatenate([e, z], -2)-target[..., None, :]
    deviation = queries[..., :-1, :]-queries[..., -1:, :]
    return np.concatenate([dot(delta, delta), dot(deviation, deviation)], -1).mean(0)


def replay(keys, values, noise, corr, alpha, beta):
    n, steps, d = keys.shape
    width = values.shape[-1]
    state = np.zeros((2, n, d, width))
    previous = np.zeros((2, n, d))
    traces = SingleTrace(2*n*len(METHODS), d)
    history = np.zeros((n, len(PROXY_FIELDS)))
    errors = []
    largest = 0.
    for t in range(steps):
        key = keys[:, t]
        value = values[:, :, t]
        state, prediction = write_with_prediction(
            state.reshape(2*n, d, width), np.tile(key, (2, 1)), value.reshape(2*n, width),
            alpha=alpha[t], beta=beta[t])
        prediction = prediction.reshape(2, n, width)
        state = state.reshape(2, n, d, width)
        raw, a, slope, size = decisions(value, prediction, key, previous, alpha[t])
        previous = projected_value(state, value)
        # The previous raw value is used only here, to verify the projection.
        if t > 0:
            direct = np.divide(dot(values[:, :, t-1], prediction), size,
                               out=np.zeros_like(size), where=size > 0.)
            if not np.isfinite(direct).all() or not np.isfinite(a).all():
                raise ArithmeticError('non-finite alignment')
            largest = max(largest, np.max(np.abs(a-direct)))
            history += proxy_score(raw, a, slope, size, corr[t], width)
        combined = np.concatenate([np.clip(raw, -1., 1.), np.full((2, n, 1), corr[t])], -1)
        inputs = np.broadcast_to(key[None, :, None, :], (2, n, len(METHODS), d))
        traces.push(inputs.reshape(-1, d), alpha=alpha[t], beta=beta[t],
                    corr=combined.ravel(), mark=t == MARK)
        if t-MARK in LAGS:
            queries = traces.direction.reshape(2, n, len(METHODS), d)
            observed = state+SIGMA*noise[:, :, len(errors)]
            errors.append(output_score(observed, queries, values[:, :, MARK]))
    if not largest <= 1e-10:
        raise ArithmeticError('projection disagrees with direct cosine')
    return history/(steps-1), np.stack(errors, 1), largest


def trial(seeds, widths=WIDTHS):
    key, corr, _, _ = schedules()
    keys = chain(innovations(seeds, 0, (LENGTH, DIM)), np.broadcast_to(key[1:], (len(seeds), LENGTH-1)))
    proxies, scores, maximum = [], [], 0.
    for width in widths:
        draws = [draw(seeds, corr, width, stream) for stream in (1, 2)]
        values, noise = [np.stack(items) for items in zip(*draws, strict=True)]
        del draws
        cells = [replay(keys, values, noise, corr, *gate_schedule(.995, beta)) for beta in WRITES]
        proxies.append(np.stack([x[0] for x in cells], 1))
        scores.append(np.stack([x[1] for x in cells], 1))
        maximum = max(maximum, *(x[-1] for x in cells))
    return np.stack(proxies, 2), np.stack(scores, 2), maximum


def metrics(proxies, scores):
    if (proxies.shape[1:] != (len(WRITES), len(WIDTHS), len(PROXY_FIELDS))
            or scores.shape != (*proxies.shape[:3], len(LAGS), len(FIELDS))):
        raise ValueError('expected all proxy and readout comparisons')
    primary, descriptive = {}, {}
    for i, beta in enumerate(WRITES):
        for j, width in enumerate(WIDTHS):
            label = f'beta={beta:.1f} p={width}'
            ms = proxies[:, i, j]
            panel = scores[:, i, j]
            mean = panel.mean(1)
            m = dict(zip(PROXY_FIELDS, ms.T, strict=True))
            y = dict(zip(FIELDS, mean.T, strict=True))
            for method in ('R', 'I', 'X'):
                primary[f'{label} M_{method}_minus_K'] = m['M_'+method]-m['M_K']
            primary[label+' Q_R_minus_K'] = y['Q_R']-y['Q_K']
            for method in ('E', 'Z'):
                for left, right in (('R', 'K'), ('X', 'K'), ('K', 'H')):
                    primary[f'{label} {method}_{left}_minus_{right}'] = (
                        y[method+'_'+left]-y[method+'_'+right])
            for method in ('R', 'K'):
                primary[f'{label} raw_{method}_minus_theory'] = m['raw_'+method]-m['theory_'+method]
            for name, column in m.items():
                descriptive[label+' writes', name] = column
            for lag, rows in [('all', mean), *zip(LAGS, panel.transpose(1, 0, 2), strict=True)]:
                for name, column in zip(FIELDS, rows.T, strict=True):
                    descriptive[f'{label} lag={lag}', name] = column
    return primary, descriptive


if __name__ == '__main__':
    blocks = []
    for start in range(0, len(TEST), 64):
        blocks.append(trial(TEST[start:start+64]))
        if len(blocks) % 8 == 0:
            print(f'{start+64} seeds', file=sys.stderr, flush=True)
    data = [np.concatenate([x[j] for x in blocks]) for j in (0, 1)]
    print('maximum alignment discrepancy', max(x[-1] for x in blocks), file=sys.stderr)
    with open(sys.argv[1], 'w', newline='') as pairs_out:
        report(sys.stdout, pairs_out, TEST, *metrics(*data), rng_seed=215, count_repeats=True)
