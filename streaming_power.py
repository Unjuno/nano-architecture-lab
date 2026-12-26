"""Readout power over earlier queries in constant history space."""
import numpy as np


class MeanPower:
    """Start with the anchor, then push one accepted key at a time.

    Values are distinct orthonormal vectors. The anchor updates C but is never
    a query. Each step returns None until there is an older non-anchor query.
    """

    def __init__(self, anchor, dtype=np.float64):
        batch, dim = anchor.shape
        self.c = np.zeros((batch, dim, dim), dtype=dtype)
        self.queries = np.zeros_like(self.c)
        self.count = 0
        self._update(anchor, 1., 1.)

    def _update(self, key, alpha, beta):
        k = np.asarray(key, dtype=self.c.dtype)
        if k.shape != self.c.shape[:2]:
            raise ValueError('inconsistent batch or key dimension')
        v = np.einsum('bij,bj->bi', self.c, k)
        outer = k[:, :, None]*v[:, None, :]
        kk = k[:, :, None]*k[:, None, :]
        q = (k*v).sum(1)[:, None, None]
        # C' = alpha² (I-beta kkᵀ) C (I-beta kkᵀ) + beta² kkᵀ
        self.c += beta*(beta*q*kk - (outer+outer.transpose(0, 2, 1)))
        self.c *= alpha**2
        self.c += beta**2*kk
        return kk

    def push(self, key, *, alpha=1., beta=1.):
        kk = self._update(key, alpha, beta)
        result = None
        if self.count:
            result = np.einsum('bij,bij->b', self.c, self.queries)/self.count
        self.queries += kk
        self.count += 1
        return result


def means(keys, lengths, dtype=np.float64):
    tracker = MeanPower(keys[:, 0], dtype)
    for n in range(1, keys.shape[1]):
        mean = tracker.push(keys[:, n])
        if n in lengths:
            if mean is None:
                raise ValueError('need at least two non-anchor writes')
            yield n, mean


class QueryPower:
    """Use an existing post-write state with arbitrary values, excluding anchor."""

    def __init__(self, batch, dim, dtype=np.float64):
        self.queries = np.zeros((batch, dim, dim), dtype=dtype)
        self.count = 0

    def read(self, state):
        if not self.count:
            raise ValueError('no prior queries')
        gram = state @ state.transpose(0, 2, 1)
        return np.einsum('bij,bij->b', gram, self.queries)/self.count

    def add(self, key):
        self.queries += key[:, :, None]*key[:, None, :]
        self.count += 1
