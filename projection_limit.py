"""Experiment 209. Compare scalar calibration to the cost of a constrained direction."""
import sys

import numpy as np

from energy_gate import replay
from energy_read import estimate, unit_and_norm
from marked_gate import LAGS, sample, schedules
from seed_report import report
from trace_gates import CASES, gate_schedule
from trace_read import dot, read

TEST = range(789800, 806184)
SIGMAS = (.03, .30)
FIELDS = ('matched', 'gated', 'empirical', 'given', 'swap', 'scalar', 'linear', 'clipped',
          'scalar_theory', 'linear_theory', 'theory_gap', 'identity_error', 'clipped_rate')


def predictors(h, covariance):
    """Best scalar multiple of h, best unconstrained direction, and exact conditional risks."""
    norm2 = dot(h, h)
    power = np.einsum('bi,bij,bj->b', h, covariance, h)
    if np.any((power <= 0) & (norm2 != 0)):
        raise ValueError('expected positive conditional energy along nonzero h')
    scalar = np.divide(norm2, power, out=np.zeros_like(power), where=power > 0)
    constrained = scalar[:, None]*h
    full = np.linalg.solve(covariance, h[..., None])[..., 0]
    delta = constrained-full
    gap = np.einsum('bi,bij,bj->b', delta, covariance, delta)
    limited_risk, full_risk = 1-dot(h, constrained), 1-dot(h, full)
    discrepancy = np.abs(limited_risk-full_risk-gap)
    if (not np.all(discrepancy <= 1e-10) or (gap < -1e-12).any()
            or (full_risk < -1e-10).any()):
        raise ArithmeticError('inconsistent conditional risks')
    return constrained, full, limited_risk, full_risk, gap, discrepancy


def evaluate(moments, predicted, state, noise, target):
    panels = []
    h = moments.cross
    base = .5*(moments.cov+moments.cov.transpose(0, 2, 1))
    for sigma in SIGMAS:
        covariance = base+sigma**2*np.eye(h.shape[1])
        limited, full, jl, jc, gap, error = predictors(h, covariance)
        y = state+sigma*noise
        raw = read(y, moments.key)
        own, given = [estimate(y, q, raw) for q in (predicted, h)]
        unit, size = unit_and_norm(own.capped)
        swap = size[::-1, :, None]*unit
        scalar, linear = read(y, limited), read(y, full)
        length = np.linalg.norm(scalar, axis=-1)
        clipped = scalar/np.maximum(length, 1.)[..., None]
        outputs = (own.matched, own.gated, own.capped, given.capped, swap, scalar, linear, clipped)
        losses = [dot(z-target, z-target).mean(0) for z in outputs]
        panels.append(np.column_stack([*losses, jl, jc, gap, error, (length > 1).mean(0)]))
    return np.stack(panels, 1)


def trial(seeds):
    key, corr, _, _ = schedules()
    inputs = sample(seeds, key, corr)
    panels = [replay(*inputs, corr, *gate_schedule(a, b), measure=evaluate)
              for _, a, b in CASES]
    return np.stack(panels, 1).swapaxes(2, 3)


def metrics(data):
    if data.shape[1:] != (len(CASES), len(SIGMAS), len(LAGS), len(FIELDS)):
        raise ValueError('expected eight condition panels')
    primary, descriptive = {}, {}
    for i, (label, _, _) in enumerate(CASES):
        for j, sigma in enumerate(SIGMAS):
            panel = data[:, i, j]
            mean = panel.mean(1)
            a, g, er, eh, x, scalar, full, _, jl, jc = mean.T[:10]
            name = f'{label} sigma={sigma:.2f}'
            for key, col in [('gated_minus_empirical', g-er), ('matched_minus_empirical', a-er),
                             ('swap_minus_empirical', x-er), ('empirical_minus_given', er-eh),
                             ('given_minus_scalar', eh-scalar), ('scalar_minus_linear', scalar-full),
                             ('given_minus_linear', eh-full),
                             ('direction_minus_scale', (scalar-full)-(eh-scalar)),
                             ('scalar_minus_theory', scalar-jl), ('linear_minus_theory', full-jc)]:
                primary[f'{name} {key}'] = col
            for lag, rows in [('all', mean), *zip(LAGS, panel.transpose(1, 0, 2), strict=True)]:
                for field, col in zip(FIELDS, rows.T, strict=True):
                    descriptive[f'{name} lag={lag}', field] = col
    return primary, descriptive


if __name__ == '__main__':
    data = np.concatenate([trial(TEST[i:i+128]) for i in range(0, len(TEST), 128)])
    print('maximum identity discrepancy', data[..., FIELDS.index('identity_error')].max(),
          file=sys.stderr)
    with open(sys.argv[1], 'w', newline='') as pairs_out:
        report(sys.stdout, pairs_out, TEST, *metrics(data), rng_seed=209)
