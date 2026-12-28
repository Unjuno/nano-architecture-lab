"""Approximate adjacent cosines with the read already used by the delta update."""
import sys

import numpy as np

from lab import step
from marked_gate import LAGS, MARK, SIGMA, sample, schedules
from seed_report import report
from single_trace import SingleTrace
from trace_read import WriteDirection, dot, read, reorient

TEST = range(678000, 686192)
METHODS = ('write', 'given', 'predicted', 'swap')
WINDOWS = ('mark', 'next', 'transitions')
DIAGNOSTICS = ('mae', 'wrong_sign')


def proxy(value, prediction):
    """Return cos(value, prediction) for unit values, and zero for missing predictions."""
    scale = np.linalg.norm(prediction, axis=-1)
    return np.clip(np.divide(dot(value, prediction), scale, out=np.zeros_like(scale),
                             where=scale > 0), -1., 1.)


def replay(keys, values, noise, corr, alpha, beta, *, mark=MARK, lags=LAGS):
    """Keep the coefficient stream for each draw independent until the swap control."""
    batch, length, dim = keys.shape
    width = values.shape[-1]
    state = np.zeros((2*batch, dim, width))
    write = WriteDirection()
    given = SingleTrace(batch, dim)
    predicted = SingleTrace(2*batch, dim)
    panel = np.empty((batch, len(lags), len(METHODS)))
    stats = np.zeros((batch, len(WINDOWS), len(DIAGNOSTICS)))
    if (not lags or min(lags) < 1 or len(set(lags)) != len(lags)
            or mark < 1 or mark+max(lags) >= length):
        raise ValueError('need a transition into and out of the marked write')
    times = {mark+lag: i for i, lag in enumerate(lags)}
    for t in range(length):
        k = keys[:, t]
        tiled = np.tile(k, (2, 1))
        v = values[:, :, t].reshape(2*batch, width)
        # This prediction must use the pre-write state. A post-write read leaks v_t.
        rhat = proxy(v, read(alpha[t]*state, tiled))
        controls = dict(alpha=alpha[t], beta=beta[t], mark=t == mark)
        write.push(k, **controls)
        given.push(k, corr=corr[t], **controls)
        predicted.push(tiled, corr=rhat, **controls)
        state, _ = step(state, tiled, v, tiled, alpha=alpha[t], beta=beta[t])
        if t:
            delta = np.column_stack((abs(corr[t]-rhat), np.sign(rhat) != np.sign(corr[t])))
            errors = delta.reshape(2, batch, 2).mean(0)
            stats[:, 2] += errors/(length-1)
            if t == mark or t == mark+1:
                stats[:, t-mark] = errors
        if t in times:
            j = times[t]
            observed = state.reshape(2, batch, dim, width)+SIGMA*noise[:, :, j]
            raw = read(observed, keys[:, mark])
            own = predicted.direction.reshape(2, batch, dim)
            for i, direction in enumerate((write.direction, given.direction, own, own[::-1])):
                result, _ = reorient(observed, direction, raw)
                error = result-values[:, :, mark]
                panel[:, j, i] = dot(error, error).mean(0)
    return panel, stats


def trial(seeds):
    key, value, alpha, beta = schedules()
    return replay(*sample(seeds, key, value), value, alpha, beta)


def metrics(panel, stats):
    mean = panel.mean(1)
    f, h, r, x = mean.T
    primary = {
        'write_minus_given': f-h,
        'write_minus_predicted': f-r,
        'predicted_gain_minus_80pct': (f-r)-.8*(f-h),
        'swap_minus_predicted': x-r,
    }
    described = {}
    for lag, values in [('all', mean), *zip(LAGS, panel.transpose(1, 0, 2), strict=True)]:
        for name, column in zip(METHODS, values.T, strict=True):
            described[lag, name] = column
    for i, window in enumerate(WINDOWS):
        for j, name in enumerate(DIAGNOSTICS):
            described[window, name] = stats[:, i, j]
    return primary, described


if __name__ == '__main__':
    blocks = [trial(TEST[start:start+128]) for start in range(0, len(TEST), 128)]
    data = [np.concatenate(items) for items in zip(*blocks, strict=True)]
    with open(sys.argv[1], 'w', newline='') as pairs_out:
        report(sys.stdout, pairs_out, TEST, *metrics(*data), rng_seed=204)
