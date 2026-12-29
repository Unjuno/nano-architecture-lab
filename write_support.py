"""Restricted read solves for the support of a specified subset of writes."""
import numpy as np

from empirical_read import solve
from trace_read import dot


def transpose(x):
    return x.swapaxes(-1, -2)


def span(mark, keys):
    """Orthonormal basis of the marked columns and selected key rows.

    The number of independent directions may vary across the batch. Suppress
    the remaining singular columns instead of treating them as observed keys.
    """
    s, k = np.asarray(mark, float), np.asarray(keys, float)
    if (s.ndim < 2 or k.ndim != s.ndim or s.shape[:-2] != k.shape[:-2] or s.shape[-2] != k.shape[-1]
            or not np.isfinite(s).all() or not np.isfinite(k).all() or min(s.shape[-2:]) < 1):
        raise ValueError('expected compatible marked state and key rows')
    u, v, _ = np.linalg.svd(np.concatenate([s, transpose(k)], -1), full_matrices=False)
    return u*(v > 1.e-12*np.maximum(v[..., :1], 1.))[..., None, :]


def project(q, v):
    return (q @ (transpose(q) @ v[..., None]))[..., 0]


def restricted(moment, cross, q, sigma):
    """Minimize the ridge quadratic inside span(q), allowing zero columns."""
    if np.ndim(sigma) or not np.isfinite(sigma) or sigma <= 0.:
        raise ValueError('positive finite noise scale required')
    reduced = transpose(q) @ moment @ q
    rhs = (transpose(q) @ cross[..., None])[..., 0]
    return (q @ solve(reduced, sigma**2, rhs)[..., None])[..., 0]


def jump(earlier, all_keys, initial, decay, sigma):
    """Unclipped risk at the positive-side limit minus risk with exact skips."""
    delta = project(all_keys, initial)-project(earlier, initial)
    return (decay/sigma)**2*dot(delta, delta)
