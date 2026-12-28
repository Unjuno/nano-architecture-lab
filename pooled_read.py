"""Current-batch alternative to a fixed denominator. No stored moments or targets."""
import numpy as np

from energy_read import unit_and_norm
from tilt_read import basis
from timed_read import TimedRead, rotate_at, rotated


def pooled_size(squared, group):
    """Root mean square over consecutive non-overlapping groups in the last axis."""
    x = np.asarray(squared, dtype=float)
    if (x.ndim < 1 or x.size == 0 or not isinstance(group, int) or group < 1
            or x.shape[-1] % group or not np.all(np.isfinite(x) & (x >= 0.))):
        raise ValueError('expected complete groups of nonnegative squared norms')
    blocks = x.reshape(*x.shape[:-1], -1, group)
    size = np.sqrt(blocks.mean(axis=-1, keepdims=True))
    return np.broadcast_to(size, blocks.shape).reshape(x.shape)


def amplitude(signal, size, absent):
    """Do not turn an absent read into a prediction using the rest of its batch."""
    raw = np.divide(signal, size, out=np.zeros_like(signal), where=(size > 0.) & ~absent)
    return np.minimum(1., raw)


def selected_unit(observed, first, active):
    if active:
        return rotated(observed, first)
    return unit_and_norm(first.projected)[0], first.absent


def pooled_read(observed, direction, *, lag, beta, sigma, group=16):
    """Read one time point from adjacent groups of contemporaneous sequences.

    Inputs end in (batch, key_dim, value_dim) and (batch, key_dim). Earlier
    axes, including repeated observations, never share a denominator.
    """
    if observed.ndim < 3 or observed.shape[:-1] != direction.shape:
        raise ValueError('inconsistent state and direction batches')
    first = basis(observed, direction)
    unit, missing = selected_unit(observed, first, rotate_at(lag, beta, sigma))
    squared = np.sum(first.projected**2, axis=-1)
    length = amplitude(unit_and_norm(direction)[1], pooled_size(squared, group), missing)
    return TimedRead(unit*length[..., None], length, missing)
