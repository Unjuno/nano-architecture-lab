"""Constant-history second moments and output gates for one marked write."""
from dataclasses import dataclass

import numpy as np


def dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def outer(a, b):
    return a[..., :, None]*b[..., None, :]


def bounded_ratio(num, den):
    """Project a scalar read multiplier to [0, 1], with zero for a null read."""
    return np.clip(np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0),
                   0., 1.)


@dataclass(frozen=True)
class ReadPlan:
    key: np.ndarray
    direction: np.ndarray
    path_gate: np.ndarray

    def estimates(self, observed):
        """Only Y, k and conditional moments are available at decision time."""
        raw = np.einsum('...ij,...i->...j', observed, self.key)
        estimate = np.einsum('...ij,...i->...j', observed, self.direction)
        gate = bounded_ratio(dot(raw, estimate), dot(raw, raw))
        return raw, estimate, gate


class MarkedMoments:
    """Track E[S Sᵀ], E[S v_current], E[S v_marked] and a scalar correlation.

    The history consists of d² + 3d + 1 floats per sequence after marking,
    including the marked key. Gate schedules must not depend on value directions.
    """
    def __init__(self, batch, dim):
        self.cov = np.zeros((batch, dim, dim))
        self.current = np.zeros((batch, dim))
        self.cross = np.zeros((batch, dim))
        self.product = np.zeros((batch, 1))
        self.key = None

    def push(self, key, *, corr, alpha, beta, mark=False):
        """Update with the adjacent cosine and the same gates as the real state."""
        k = np.asarray(key, dtype=float)
        if k.shape != self.current.shape or not np.isfinite(k).all():
            raise ValueError('expected one finite key per sequence')
        r, a, b = [np.broadcast_to(value, (len(k),))[:, None] for value in (corr, alpha, beta)]
        if not (np.all(np.abs(r) <= 1) and np.all((0 <= a) & (a <= 1))
                and np.all((0 <= b) & (b <= 1))):
            raise ValueError('cosines must be in [-1, 1] and gates in [0, 1]')

        def propagate(v):
            return a*(v-b*k*dot(k, v)[:, None])

        # With A = alpha (I - beta k k^T), z = E[A S_prev v_new].
        z = r*propagate(self.current)
        ck = np.einsum('bij,bj->bi', self.cov, k)
        bcol = b*k
        cross_term = outer(bcol, ck)
        innovation = outer(bcol, z)
        self.cov = (a[..., None]**2 * (
            self.cov-cross_term-cross_term.swapaxes(1, 2)
            + dot(k, ck)[:, None, None]*outer(bcol, bcol))
            + outer(bcol, bcol)+innovation+innovation.swapaxes(1, 2))
        self.current = z+bcol
        if mark:
            self.key = k.copy()
            self.cross = self.current.copy()
            self.product.fill(1.)
        elif self.key is not None:
            self.product *= r
            self.cross = propagate(self.cross)+self.product*bcol

    def plan(self, sigma):
        if self.key is None:
            raise ValueError('no marked write')
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError('expected nonnegative finite noise')
        cov = (self.cov+self.cov.swapaxes(1, 2))*.5+sigma**2*np.eye(self.cov.shape[-1])
        if sigma > 0:
            direction = np.linalg.solve(cov, self.cross[..., None])[..., 0]
        else:
            direction = (np.linalg.pinv(cov, rcond=1e-12, hermitian=True)
                         @ self.cross[..., None])[..., 0]
        power = np.einsum('bi,bij,bj->b', self.key, cov, self.key)
        return ReadPlan(self.key, direction, bounded_ratio(dot(self.key, self.cross), power))
