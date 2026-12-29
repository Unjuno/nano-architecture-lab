"""Protection and read gating when only a range or an independent noise sample is known."""
from typing import NamedTuple

import numpy as np


class Estimate(NamedTuple):
    row: np.ndarray
    matrix: np.ndarray


def estimate(first, second):
    """Estimate sigma squared from two observations of the same d by p state.

    Each noise entry has variance sigma squared / p. The first row of each
    observation suffices for the first estimate. Both are unbiased.
    """
    a, b = np.asarray(first, float), np.asarray(second, float)
    if a.shape != b.shape or a.ndim < 2 or min(a.shape[-2:]) < 1:
        raise ValueError('two nonempty matrices with identical shapes required')
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('observations must be finite')
    rows = np.sum((a-b)**2, axis=-1)/2.
    return Estimate(rows[..., 0], rows.mean(-1))


def best(profile, variance):
    """Choose a joint gate. The associated direction is profile.direction(gate)."""
    v = np.asarray(variance, float)
    if not (np.isfinite(v) & (v >= 0.)).all():
        raise ValueError('finite nonnegative variance required')
    sigma = np.sqrt(v)
    grid = profile.stationary(sigma)
    values = profile.value(grid, sigma)
    return np.take_along_axis(grid, values.argmin(0, keepdims=True), axis=0)[0]


def robust(profile, low, high):
    """Minimize worst excess loss relative to a controller that knows the variance.

    For a fixed gate the regret is convex in the unknown variance, so only the
    two ends matter. Their difference is affine in the squared gate. Include
    stationary points of both pieces as well as the switch and both endpoints.
    """
    if not (np.isfinite(low) and np.isfinite(high) and 0. <= low <= high):
        raise ValueError('expected finite ordered nonnegative variances')
    if low == high:
        return best(profile, low)
    grids = [profile.stationary(np.sqrt(v)) for v in (low, high)]
    scores = [profile.value(grid, np.sqrt(v)) for grid, v in zip(grids, (low, high), strict=True)]
    floor, ceiling = (x.min(0) for x in scores)
    switch = np.sqrt(np.clip((ceiling-floor)/(high-low), 0., 1.))
    gates = np.concatenate([*grids, switch[None]], axis=0)
    regrets = np.maximum(profile.value(gates, np.sqrt(low))-floor,
                         profile.value(gates, np.sqrt(high))-ceiling)
    return np.take_along_axis(gates, regrets.argmin(0, keepdims=True), axis=0)[0]
