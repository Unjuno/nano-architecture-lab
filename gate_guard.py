"""Replicate marked-gate effects and preserve the upper boundary of the path-only gate."""
import sys

import numpy as np

from marked_gate import LAGS, replay, sample, schedules
from marked_read import dot
from seed_report import report

TEST = range(619400, 627592)
FIELDS = ('state', 'path', 'swap', 'guard', 'saturated', 'changed', 'guard_minus_state')


def guard(gate, path):
    """If the constrained path solution is one, preserve full exposure."""
    return np.where(path == 1., 1., gate)


def score(plan, observed, target):
    raw, _, state = plan.estimates(observed)
    path = np.broadcast_to(plan.path_gate, state.shape)
    combined = guard(state, path)
    def error(multiplier):
        diff = multiplier[..., None]*raw-target
        return dot(diff, diff)
    own = error(state)
    guarded = error(combined)
    return np.stack([own, error(path), error(state[::-1]), guarded, path == 1.,
                     combined != state, guarded-own], -1)


def trial(seeds):
    key, value, alpha, beta = schedules()
    return replay(*sample(seeds, key, value), value, alpha, beta, scorer=score)


def metrics(data):
    state, path, swap, combined = data[:, :, :4].transpose(2, 0, 1)
    primary = {
        'state_minus_path': (state-path).mean(1),
        'state_minus_swap': (state-swap).mean(1),
        'lag1_state_minus_path': (state-path)[:, 0],
        'guard_minus_state': (combined-state).mean(1),
    }
    described = {}
    for lag, values in [('all', data.mean(1)), *zip(LAGS, data.transpose(1, 0, 2), strict=True)]:
        for name, column in zip(FIELDS, values.T, strict=True):
            described[lag, name] = column
    return primary, described


if __name__ == '__main__':
    data = np.concatenate([trial(TEST[start:start+128]) for start in range(0, len(TEST), 128)])
    with open(sys.argv[1], 'w', newline='') as pairs_out:
        report(sys.stdout, pairs_out, TEST, *metrics(data), rng_seed=198)
