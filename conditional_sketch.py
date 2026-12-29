"""Keep the marked and current cross moments exact. Compress only the remaining energy."""
from typing import NamedTuple

import numpy as np

from empirical_read import bound
from trace_read import controls, propagate, read


def reduce_columns(columns, rank):
    """Best rank-r factor and two sizes of the dropped positive part."""
    batch, d, count = columns.shape
    if type(rank) is not int or rank < 0 or rank > d:
        raise ValueError('rank must be an integer from zero to the key dimension')
    if count <= rank:
        empty = np.zeros(batch)
        return np.pad(columns, ((0, 0), (0, 0), (0, rank-count))), empty, empty.copy()
    if count == 1 and rank == 0:
        lost = np.sum(columns[..., 0]**2, -1)
        return columns[..., :0].copy(), lost, lost.copy()
    u, s, _ = np.linalg.svd(columns, full_matrices=False)
    retained = u[:, :, :rank]*s[:, None, :rank]
    drop = s[:, rank:]**2
    return retained, np.max(drop, axis=-1, initial=0.), drop.sum(-1)


class MomentSketch(NamedTuple):
    """Single mark, supplied correlations. No old values, keys, or full Gram retained."""

    cross: np.ndarray
    orthogonal: np.ndarray
    product: np.ndarray
    factor: np.ndarray
    ceiling: np.ndarray
    mass: np.ndarray

    @classmethod
    def mark(cls, state, value, rank):
        s, v = np.asarray(state, float), np.asarray(value, float)
        if (s.ndim != 3 or min(s.shape) < 1 or v.shape != s.shape[::2]
                or not np.isfinite(s).all() or not (abs(np.sum(v*v, -1)-1.) < 1.e-12).all()):
            raise ValueError('expected a finite state and matching unit target per batch row')
        q = (s @ v[..., None])[..., 0]
        residual = s-q[..., None]*v[:, None, :]
        factor, ceiling, mass = reduce_columns(residual, rank)
        return cls(q, np.zeros_like(q), np.ones(len(q)), factor, ceiling, mass)

    def advance(self, key, *, alpha, beta, corr):
        """Append one innovation column and compress. No observation or value vector is used."""
        k, a, b = controls(key, alpha, beta)
        r = np.broadcast_to(np.asarray(corr, float), self.product.shape)
        if (k.shape != self.cross.shape or not (abs(np.sum(k*k, -1)-1.) < 1.e-12).all()
                or not (abs(r) <= 1.).all()):
            raise ValueError('need matching unit keys and valid cosines')
        h = self.product
        product = r*h
        old = r*np.sqrt((1.-h)*(1.+h))
        new = np.sqrt((1.-r)*(1.+r))
        length = np.hypot(old, new)
        # At |h|=|r|=1 the entire non-target current direction is zero.
        scale = np.where(length > 0., length, 1.)
        prior = propagate(self.orthogonal, k, a, b)
        q = propagate(self.cross, k, a, b)+(b*product[:, None])*k
        y = (old/scale)[:, None]*prior+(b*length[:, None])*k
        along = k[:, None] @ self.factor
        left = a[..., None]*(self.factor-(b*k)[..., None]*along)
        shifted = np.concatenate([left, ((new/scale)[:, None]*prior)[..., None]], -1)
        factor, dropped, trace = reduce_columns(shifted, self.factor.shape[-1])
        decay = a[:, 0]**2
        return MomentSketch(q, y, product, factor,
                            decay*self.ceiling+dropped, decay*self.mass+trace)

    def columns(self):
        return np.concatenate([self.cross[..., None], self.orthogonal[..., None], self.factor], -1)

    def current(self):
        h = self.product
        return h[:, None]*self.cross+np.sqrt((1.-h)*(1.+h))[:, None]*self.orthogonal

    def coefficient(self, sigma, *, load='trace'):
        """Solve in r+2 dimensions. The first column of the factor is the query."""
        if np.ndim(sigma) != 0 or not np.isfinite(sigma) or sigma <= 0.:
            raise ValueError('need a positive noise scale')
        f = self.columns()
        if load == 'none':
            diagonal = np.zeros(len(f))
        elif load == 'trace':
            diagonal = self.mass/f.shape[1]
        elif load == 'upper':
            diagonal = self.ceiling
        else:
            raise ValueError('unknown diagonal correction')
        small = f.swapaxes(-2, -1) @ f
        gamma = sigma**2+diagonal
        eye = np.eye(f.shape[-1])
        solution = np.linalg.solve(small+gamma[:, None, None]*eye, eye[:, :1])
        return (f @ solution)[..., 0]

    def read(self, observed, sigma, *, load='trace'):
        y = np.asarray(observed, float)
        if y.ndim != 3 or y.shape[:2] != self.cross.shape or not y.shape[-1] or not np.isfinite(y).all():
            raise ValueError('need matching observed states')
        return bound(read(y, self.coefficient(sigma, load=load))).output
