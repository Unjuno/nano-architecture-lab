"""Estimate noise energy with two signed probes of each row of a fixed state."""
import numpy as np


def orientations(rows, flipped):
    """First repeat the positive queries, then negate the last flipped queries."""
    if (not isinstance(rows, (int, np.integer)) or not isinstance(flipped, (int, np.integer))
            or rows < 1 or not 0 <= flipped <= rows):
        raise ValueError('expected a positive row count and a valid reversal count')
    return np.where(np.arange(rows) < rows-flipped, 1., -1.)


def contrast(first, second, signs):
    """Cancel the unknown state, returning a variance estimate per input pair."""
    a, b = np.asarray(first, float), np.asarray(second, float)
    s = np.asarray(signs, float)
    if (a.ndim < 2 or min(a.shape[-2:]) < 1 or a.shape != b.shape
            or s.shape != a.shape[-2:-1] or not np.all(abs(s) == 1.)):
        raise ValueError('expected equal nonempty matrices and one sign per row')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('measurements must be finite')
    residual = a-s[:, None]*b
    return np.sum(residual*residual, axis=-1).mean(-1)/2.


def moments(rows, width, flipped, before, after):
    """Mean and variance of the contrast estimate divided by true noise energy.

    before and after are fractions of variance shared by both probes, either
    upstream or downstream of the signed query. Coordinates are independent.
    """
    s = orientations(rows, flipped)
    if (not isinstance(width, (int, np.integer)) or width < 1
            or not (0. <= before <= 1. and 0. <= after <= 1. and before+after <= 1.)):
        raise ValueError('invalid width or shared fractions')
    relative = 1.-before-s*after
    return relative.mean(), 2.*np.mean(relative**2)/(rows*width)
