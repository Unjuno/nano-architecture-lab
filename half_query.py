"""A dual read with independent state and coefficient storage precisions."""
from typing import NamedTuple

import numpy as np

from empirical_read import bound
from lab import write_with_prediction
from row_code import decompose, encode
from trace_read import read

UNIT = 2.**-11


def store(array, half):
    """Round only at a storage boundary. All arithmetic is performed in binary64."""
    with np.errstate(over='raise', invalid='raise'):
        out = np.asarray(array, np.float16 if half else np.float64)
    if not np.isfinite(out).all():
        raise ArithmeticError('nonfinite stored value')
    return out


def prepare(factor, target, sigma):
    """Compute x = (S S' + sigma^2 I)^-1 S h in singular coordinates."""
    s = factor.singular
    gain = s/(s*s+np.asarray(sigma)[..., None]**2)
    return encode(factor.left, encode(factor.right, target)*np.where(factor.keep, gain, 0.))


def restore(factor, query, sigma, *, limit=False):
    """Recover the projected target, optionally limiting only the inverse term."""
    s = factor.singular
    sig = np.asarray(sigma)[..., None]
    inverse = sig*sig/np.where(factor.keep, s, np.inf)
    if limit:
        inverse = np.minimum(inverse, sig/np.sqrt(UNIT))
    gain = np.where(factor.keep, s+inverse, 0.)
    return bound(read(factor.right, read(factor.left, query)*gain)).output


class StoredQuery(NamedTuple):
    """A single mark. Only S and a key-sized query are persisted between writes."""

    state: np.ndarray
    sigma: float
    half_state: bool = True
    half_query: bool = True
    limit: bool = False
    query: np.ndarray | None = None

    def write(self, key, value, *, alpha, beta, mark=False):
        if (not np.isscalar(self.sigma) or not np.isfinite(self.sigma) or self.sigma <= 0.
                or not 0. <= alpha <= 1. or not 0. <= beta <= 1.):
            raise ValueError('expected scalar gates and a positive noise scale')
        if mark and (beta != 1. or self.query is not None):
            raise ValueError('a single mark at full writing rate is required')
        k, v = np.asarray(key, float), np.asarray(value, float)
        old = np.asarray(self.state, float)
        if (old.ndim != 3 or k.shape != old.shape[:2] or v.shape != old.shape[::2]
                or not np.isfinite(old).all()):
            raise ValueError('expected matching state, key and value batches')
        for x in (k, v):
            if not (abs(np.sum(x*x, -1)-1.) <= 1.e-12).all():
                raise ValueError('expected unit inputs')
        state, _ = write_with_prediction(old, k, v, alpha=alpha, beta=beta)
        saved = store(state, self.half_state)
        current = saved.astype(float, copy=False)
        if mark:
            target = bound(read(current, k)).output
        elif self.query is not None:
            target = restore(decompose(old), self.query.astype(float), self.sigma, limit=self.limit)
        else:
            return self._replace(state=saved)
        query = prepare(decompose(current), target, self.sigma)
        return self._replace(state=saved, query=store(query, self.half_query))

    def read(self, observed):
        y = np.asarray(observed, float)
        if self.query is None:
            raise ValueError('no marked value')
        if y.shape != self.state.shape or not np.isfinite(y).all():
            raise ValueError('invalid observation')
        return bound(read(y, self.query.astype(float))).output
