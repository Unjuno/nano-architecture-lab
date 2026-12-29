"""Hard null removal, continuous attenuation and output-path controls."""
from typing import NamedTuple

import numpy as np

from empirical_read import bound


class NullPlan(NamedTuple):
    raw: np.ndarray
    restricted: np.ndarray
    smooth: np.ndarray
    energy: np.ndarray
    rank: np.ndarray


class MomentRoot(NamedTuple):
    """Factor conditional row moments by adding one innovation axis per step."""

    factor: np.ndarray
    recent: np.ndarray

    def advance(self, key, *, alpha, beta, corr):
        k, a, b, r = (np.asarray(x, float) for x in (key, alpha, beta, corr))
        if (k.shape != self.factor.shape[:-1] or self.recent.shape != self.factor.shape[:-2]+self.factor.shape[-1:]
                or not np.isfinite(k).all() or any(x.ndim for x in (a, b, r))
                or not (0. <= a <= 1. and 0. <= b <= 1. and -1. <= r <= 1.)):
            raise ValueError('invalid key, root, or scalar control')
        v = np.concatenate([r*self.recent, np.full_like(self.recent[..., :1], np.sqrt(1.-r*r))], -1)
        prior = np.concatenate([a*self.factor, np.zeros_like(self.factor[..., :1])], -1)
        e = v-(k[..., None, :] @ prior)[..., 0, :]
        return MomentRoot(prior+b*k[..., None]*e[..., None, :], v)


def plan(factor, candidate, sigma):
    """Compute U, N, W from a factor B satisfying E[S S^T] = B B^T."""
    matrix, u = np.asarray(factor, float), np.asarray(candidate, float)
    if (u.ndim < 1 or u.shape[-1] == 0 or matrix.shape[:-1] != u.shape or not matrix.shape[-1]
            or not np.isfinite(matrix).all() or not np.isfinite(u).all()):
        raise ValueError('need a moment factor and matching cross moment')
    if np.ndim(sigma) or not np.isfinite(sigma) or sigma <= 0.:
        raise ValueError('need a positive noise scale')
    basis, s, _ = np.linalg.svd(matrix, full_matrices=False)
    keep = s > 1.e-12*np.maximum(1., s[..., :1])
    z = (basis.swapaxes(-1, -2) @ u[..., None])[..., 0]*keep
    lam = s*s
    denom = lam+sigma**2
    coordinates = np.stack([z, z/denom, z*lam/denom**2], -1)
    inside, restricted, smooth = np.moveaxis(basis @ coordinates, -1, 0)
    rank = keep.sum(-1)
    null = np.where((rank == u.shape[-1])[..., None], 0., u-inside)
    energy = np.sum(null*null, axis=-1)/sigma**2
    return NullPlan(restricted+null/sigma**2, restricted, smooth, energy, rank)


def transplant(direction, length):
    """Use one observed direction and the other's capped norm, zero at a null direction."""
    a, b = np.broadcast_arrays(np.asarray(direction, float), np.asarray(length, float))
    norm = np.linalg.norm(a, axis=-1)
    goal = np.minimum(1., np.linalg.norm(b, axis=-1))
    ratio = np.divide(goal, norm, out=np.zeros_like(norm), where=norm > 0.)
    # Make unchanged capped lengths exact even when two large norms differ.
    return np.where((goal == np.minimum(norm, 1.))[..., None], bound(a).output, a*ratio[..., None])


def paths(observation, queries):
    """Return U, N, N direction with U length, U direction with N length, and W."""
    weights = np.stack([queries.raw, queries.restricted, queries.smooth], -1)
    y = np.asarray(observation, float)
    if y.ndim < 2 or y.shape[-2] != weights.shape[-2] or not np.isfinite(y).all():
        raise ValueError('invalid observed state')
    raw, clean, soft = np.moveaxis(y.swapaxes(-1, -2) @ weights, -1, 0)
    return np.stack([bound(raw).output, bound(clean).output, transplant(clean, raw),
                     transplant(raw, clean), bound(soft).output], -2)
