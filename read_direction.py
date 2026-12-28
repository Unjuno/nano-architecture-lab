"""Separate changes in output direction and norm at fixed Gated DeltaNet state."""
import sys

import numpy as np

from marked_gate import LAGS, replay, sample, schedules
from marked_read import dot
from seed_report import report

TEST = range(636200, 644392)
FIELDS = ('gated', 'turn_only', 'resize_only', 'prediction', 'turn_at_fixed_norm',
          'direction_gain', 'norm_gain', 'gated_norm', 'prediction_norm', 'exceeds_raw',
          'null_raw', 'null_prediction')


def with_length(x, length, fallback):
    """Use the fallback direction only when x is zero. If both vanish return zero."""
    source = np.where((dot(x, x) == 0)[..., None], fallback, x)
    magnitude = np.linalg.norm(source, axis=-1)
    ratio = np.divide(length, magnitude, out=np.zeros_like(magnitude), where=magnitude > 0)
    return source*ratio[..., None]


def outputs(raw, prediction, gate):
    gated = gate[..., None]*raw
    turn = with_length(prediction, np.linalg.norm(gated, axis=-1), raw)
    resize = with_length(raw, np.linalg.norm(prediction, axis=-1), prediction)
    return gated, turn, resize, prediction


def score(plan, observed, target):
    raw, z, gate = plan.estimates(observed)
    gated, turn, resize, direct = outputs(raw, z, gate)
    fixed_length = np.linalg.norm(gated, axis=-1)
    new_length = np.linalg.norm(z, axis=-1)
    raw_length = np.linalg.norm(raw, axis=-1)
    np.testing.assert_allclose(np.linalg.norm(turn, axis=-1), fixed_length, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(resize, axis=-1), new_length, atol=1e-14, rtol=1e-14)
    a, b, c, d = [dot(x-target, x-target) for x in (gated, turn, resize, direct)]
    # The energy terms cancel when changing only direction.
    np.testing.assert_allclose(a-b, 2*dot(turn-gated, target), atol=2e-14, rtol=1e-13)
    direction = .5*((a-b)+(c-d))
    norm = .5*((a-c)+(b-d))
    np.testing.assert_allclose(direction+norm, a-d, atol=1e-14, rtol=1e-14)
    return np.stack([a, b, c, d, a-b, direction, norm, fixed_length, new_length,
                     new_length > raw_length, raw_length == 0, new_length == 0], -1)


def trial(seeds):
    key, value, alpha, beta = schedules()
    return replay(*sample(seeds, key, value), value, alpha, beta, scorer=score)


def metrics(data):
    mean = data.mean(1)
    primary = {f'turn_after_{lag}': data[:, i, 4] for i, lag in enumerate(LAGS)}
    primary['direction_minus_norm'] = mean[:, 5]-mean[:, 6]
    described = {}
    for lag, values in [('all', mean), *zip(LAGS, data.transpose(1, 0, 2), strict=True)]:
        for name, column in zip(FIELDS, values.T, strict=True):
            described[lag, name] = column
    return primary, described


if __name__ == '__main__':
    data = np.concatenate([trial(TEST[start:start+128]) for start in range(0, len(TEST), 128)])
    with open(sys.argv[1], 'w', newline='') as pairs_out:
        report(sys.stdout, pairs_out, TEST, *metrics(data), rng_seed=200)
