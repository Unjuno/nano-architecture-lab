"""Experiment 207. Combine a cross-moment read with a scalar output gate."""
import sys

import numpy as np

from energy_read import estimate
from marked_gate import LAGS, MARK, SIGMA, sample, schedules
from marked_read import MarkedMoments
from predicted_memory import PredictedMemory
from seed_report import report
from trace_gates import CASES, gate_schedule
from trace_read import dot

TEST = range(707300, 723684)
READS = ('matched', 'unscaled', 'capped', 'gated', 'swap')
DETAILS = ('gate', 'unit_limit', 'raw_limit', 'absent')
FIELDS = ('state', 'linear', *(f'{t}_{name}' for t in ('R', 'H') for name in READS),
          *(f'{t}_{name}' for t in ('R', 'H') for name in DETAILS))


def evaluate(moments, predicted, observed, target):
    """The two independent draws share keys. Only scoring sees the marked value."""
    raw, linear, gate = moments.plan(SIGMA).estimates(observed)
    outputs, diagnostics = [gate[..., None]*raw, linear], []
    for direction in (predicted, moments.cross):
        result = estimate(observed, direction, raw)
        outputs.extend([*result[:4], result.gate[::-1, :, None]*result.matched])
        diagnostics.extend(result[4:])
    errors = [dot(x-target, x-target) for x in outputs]
    return np.stack([*errors, *diagnostics], axis=-1).mean(0)


def observe(moments, predicted, state, noise, target):
    return evaluate(moments, predicted, state+SIGMA*noise, target)


def replay(keys, values, noise, corr, alpha, beta, *, measure=observe):
    n, length, dim = keys.shape
    width = values.shape[-1]
    truth = MarkedMoments(n, dim)
    memory = PredictedMemory(2*n, dim, width)
    panel = []
    for t in range(length):
        k = keys[:, t]
        controls = dict(alpha=alpha[t], beta=beta[t], mark=t == MARK)
        memory.write(np.tile(k, (2, 1)), values[:, :, t].reshape(2*n, width), **controls)
        truth.push(k, corr=corr[t], **controls)
        if t-MARK in LAGS:
            state = memory.state.reshape(2, n, dim, width)
            predicted = memory.trace.direction.reshape(2, n, dim)
            panel.append(measure(truth, predicted, state, noise[:, :, len(panel)],
                                 values[:, :, MARK]))
    return np.stack(panel, 1)


def trial(seeds):
    keys, corr, _, _ = schedules()
    inputs = sample(seeds, keys, corr)
    return np.stack([replay(*inputs, corr, *gate_schedule(a, b)) for _, a, b in CASES], 1)


def metrics(data):
    if data.shape[1:] != (len(CASES), len(LAGS), len(FIELDS)):
        raise ValueError('missing energy-gate observation')
    primary, descriptive = {}, {}
    for i, (label, _, _) in enumerate(CASES):
        panel = data[:, i]
        mean = panel.mean(1)
        b, c, ar, ur, er, gr, xr, ah, _, _, gh, xh = mean[:, :12].T
        for name, value in [('matched_minus_gated_R', ar-gr), ('swap_minus_gated_R', xr-gr),
                            ('state_minus_gated_R', b-gr), ('unscaled_minus_gated_R', ur-gr),
                            ('gated_minus_capped_R', gr-er), ('matched_minus_gated_H', ah-gh),
                            ('swap_minus_gated_H', xh-gh), ('state_minus_linear', b-c),
                            ('gated_gain_minus_80pct', b-gr-.8*(b-c)), ('gated_R_minus_H', gr-gh)]:
            primary[f'{label}_{name}'] = value
        for lag, rows in [('all', mean), *zip(LAGS, panel.transpose(1, 0, 2), strict=True)]:
            for name, value in zip(FIELDS, rows.T, strict=True):
                descriptive[f'{label} lag={lag}', name] = value
    return primary, descriptive


if __name__ == '__main__':
    data = np.concatenate([trial(TEST[i:i+128]) for i in range(0, len(TEST), 128)])
    with open(sys.argv[1], 'w', newline='') as pairs_out:
        report(sys.stdout, pairs_out, TEST, *metrics(data), rng_seed=207)
