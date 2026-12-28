"""Estimate neighboring cosines using one projection of the previous value."""
import numpy as np

from trace_read import dot


def projected_value(state, value):
    """One key-dimensional vector per sequence, computed right after each write."""
    return np.einsum('...ij,...j->...i', state, value)


def alignment(key, prediction, projected, alpha):
    """Recover cos(prediction, previous value) from S_prev v_prev and the current key."""
    length = np.linalg.norm(prediction, axis=-1)
    inner = np.asarray(alpha)*dot(key, projected)
    return np.clip(np.divide(inner, length, out=np.zeros_like(length), where=length > 0.), -1., 1.)


def gain(a, width):
    """Least-squares slope for a uniform prior over true adjacent cosines."""
    if width < 2:
        raise ValueError('tangent dimension must be positive')
    a = np.asarray(a, dtype=float)
    if not (np.abs(a) <= 1.).all():
        raise ValueError('expected a cosine in [-1, 1]')
    return a/(a*a+(2./(width-1))*(1.-a*a))


def measurements(value, prediction, key, projected, alpha):
    """Use only write-time data. The true adjacent cosine is not an input."""
    length = np.linalg.norm(prediction, axis=-1)
    observed = np.divide(dot(value, prediction), length, out=np.zeros_like(length), where=length > 0.)
    a = alignment(key, prediction, projected, alpha)
    return observed, a, gain(a, value.shape[-1]), length


def adjusted(value, prediction, key, projected, alpha):
    """Apply the variance-aware slope and clip the result to a valid cosine."""
    observed, _, factor, _ = measurements(value, prediction, key, projected, alpha)
    return np.clip(observed*factor, -1., 1.)
