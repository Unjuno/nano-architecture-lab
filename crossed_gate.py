"""Value and noise matching in a crossed two-by-two exchange of output gates."""
import sys

import numpy as np

from marked_gate import LAGS, sample, schedules, stream
from marked_read import dot
from seed_report import report

TEST = range(627800, 635992)
SIGMAS = (0., .03, .30)
FIELDS = ('own', 'value_swap', 'noise_swap', 'both_swap',
          'value_effect', 'noise_effect', 'interaction')


def cells(plan, state, noise, sigma, target):
    """Cross two values and two noises. Hold each recipient read and target fixed."""
    if len(state) != 2 or noise.shape != state.shape or target.shape != state.shape[:2]+state.shape[-1:]:
        raise ValueError('expected two states, two noises and two targets per key')
    observed = state[:, None]+sigma*noise[None, :]
    raw, _, gate = plan.estimates(observed)
    errors = []
    for donor in (gate, gate[::-1], gate[:, ::-1], gate[::-1, ::-1]):
        residual = donor[..., None]*raw-target[:, None]
        errors.append(dot(residual, residual))
    return np.stack(errors, axis=-1)


def effects(losses):
    own, value, noise, both = losses.T
    by_value = .5*((value-own)+(both-noise))
    by_noise = .5*((noise-own)+(both-value))
    interaction = (both-value)-(noise-own)
    return np.column_stack((losses, by_value, by_noise, interaction))


def measure(moments, state, noise, target):
    panels = []
    for sigma in SIGMAS:
        errors = cells(moments.plan(sigma), state, noise, sigma, target)
        panels.append(effects(errors.mean((0, 1))))
    return np.stack(panels, axis=1)


def trial(seeds):
    key, value, alpha, beta = schedules()
    return stream(*sample(seeds, key, value), value, alpha, beta, measure)


def metrics(data):
    if data.shape[1:] != (len(LAGS), len(SIGMAS), len(FIELDS)):
        raise ValueError('unexpected number of delays, noise levels or metrics')
    # At sigma=0 a swap of identical noise realizations has exactly zero effect.
    np.testing.assert_array_equal(data[:, :, 0, 5:], 0.)
    np.testing.assert_allclose(data[..., 4]+data[..., 5], data[..., 3]-data[..., 0], atol=1e-15)
    mean = data.mean(1)
    primary = {
        'value_at_003': mean[:, 1, 4],
        'value_minus_noise_at_003': mean[:, 1, 4]-mean[:, 1, 5],
        'noise_030_minus_003': mean[:, 2, 5]-mean[:, 1, 5],
    }
    described = {}
    for lag, values in [('all', mean), *zip(LAGS, data.transpose(1, 0, 2, 3), strict=True)]:
        for j, sigma in enumerate(SIGMAS):
            for name, column in zip(FIELDS, values[:, j].T, strict=True):
                described[f'lag={lag} sigma={sigma:.2f}', name] = column
    return primary, described


if __name__ == '__main__':
    data = np.concatenate([trial(TEST[start:start+128]) for start in range(0, len(TEST), 128)])
    with open(sys.argv[1], 'w', newline='') as pairs_out:
        report(sys.stdout, pairs_out, TEST, *metrics(data), rng_seed=199)
