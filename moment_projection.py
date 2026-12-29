"""Project an inconsistent target cross moment onto a fixed state ellipsoid."""
from typing import NamedTuple

import numpy as np


class Projection(NamedTuple):
    """Feasible target and two controls, all in the original coordinates."""

    feasible: np.ndarray
    in_range: np.ndarray
    radial: np.ndarray
    multiplier: np.ndarray
    removed_energy: np.ndarray
    radial_norm2: np.ndarray
    rank: np.ndarray


def project(gram, cross, sigma):
    """Minimize (z-q)' (M+sigma² I)^-1 (z-q) subject to zz' <= M.

    M is symmetric positive semidefinite. Tiny eigenvalues are treated as zero
    in the constraint. Scalar sigma is positive. Leading batch axes may broadcast.
    The controls only remove null components or only enforce the noisy bound.
    """
    gram, cross = np.asarray(gram, float), np.asarray(cross, float)
    if (cross.ndim == 0 or not cross.shape[-1] or gram.ndim < 2
            or gram.shape[-2:] != (cross.shape[-1],)*2
            or not np.isfinite(gram).all() or not np.isfinite(cross).all()):
        raise ValueError('need finite square moments with a matching target')
    if np.ndim(sigma) != 0 or not np.isfinite(sigma) or sigma <= 0.:
        raise ValueError('need a strictly positive noise scale')
    d = cross.shape[-1]
    tol = 64.*np.finfo(float).eps*d
    if np.any(np.max(abs(gram-gram.swapaxes(-2, -1)), (-1, -2)) >
              tol*np.maximum(1., np.max(abs(gram), (-1, -2)))):
        raise ValueError('the second moment must be symmetric')
    m, basis = np.linalg.eigh(.5*(gram+gram.swapaxes(-2, -1)))
    cutoff = tol*np.maximum(1., m[..., -1:])
    if np.any(m < -cutoff):
        raise ValueError('the second moment must be positive semidefinite')
    q = (basis.swapaxes(-2, -1) @ cross[..., None])[..., 0]
    m, q = np.broadcast_arrays(m, q)
    keep = m > cutoff
    v = np.maximum(m, 0.)+float(sigma)**2
    u = np.where(keep, q, 0.)
    radial_norm2 = np.sum(q*q/v, axis=-1)
    # Replace null denominators by a harmless positive number. u is zero there.
    retained = np.where(keep, m, 1.)
    scale = v/retained

    def shrink(level):
        return u/(1.+level[..., None]*scale)

    def norm2(vector):
        return np.sum(vector**2/retained, axis=-1)

    active = norm2(u) > 1.
    low = np.zeros_like(radial_norm2)
    # m/(m + lambda*v)^2 <= 1/(4*sigma^2*lambda^2) for lambda > 0.
    high = np.where(active, np.linalg.norm(u, axis=-1)/(2.*sigma), 0.)
    if np.any(active):
        for _ in range(72):
            mid = .5*(low+high)
            larger = norm2(shrink(mid)) > 1.
            low, high = np.where(larger, mid, low), np.where(larger, high, mid)
    answer = shrink(high)
    if np.any(norm2(answer) > 1.+1.e-11):
        raise ArithmeticError('projection did not yield a feasible moment')
    smooth = cross/np.sqrt(np.maximum(1., radial_norm2))[..., None]

    def original(coords):
        return (basis @ coords[..., None])[..., 0]

    inside = np.where(keep.all(axis=-1, keepdims=True), cross, original(u))
    final = np.where(active[..., None], original(answer), inside)
    return Projection(final, inside, smooth, high,
                      np.sum((q-u)**2/v, axis=-1), radial_norm2, keep.sum(axis=-1))
