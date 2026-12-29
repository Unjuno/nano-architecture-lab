"""Choose among nearest binary16 rounding and its single-coordinate alternatives."""
from typing import NamedTuple

import numpy as np

from empirical_read import bound
from half_query import prepare, restore, store
from lab import write_with_prediction
from row_code import decompose
from trace_read import read


class Costs(NamedTuple):
    nearest: np.ndarray
    step: np.ndarray
    decode: np.ndarray
    risk: np.ndarray

    def index(self, rule):
        if rule == 'decode':
            costs = self.decode
        elif rule == 'read':
            costs = self.risk
        elif rule == 'both':
            costs = np.where(self.risk <= self.risk[..., :1], self.decode, np.inf)
        else:
            raise ValueError('unknown rounding rule')
        return np.argmin(costs, axis=-1)

    def choose(self, index):
        which = np.arange(1, self.step.shape[-1]+1)
        jump = np.where(which == index[..., None], self.step, 0.)
        return store(self.nearest+jump, True)


def alternatives(query):
    x = np.asarray(query, float)
    low = store(x, True)
    nearest = low.astype(float)
    direction = np.where(x > nearest, np.inf, -np.inf).astype(np.float16)
    with np.errstate(over='ignore', under='ignore'):
        other = np.nextafter(low, direction).astype(float)
    neighbor = np.where((x == nearest) | ~np.isfinite(other), nearest, other)
    return nearest, neighbor-nearest


def costs(factor, query, sigma):
    """Return both quadratic errors of d+1 choices, using d singular coordinates.

    Requires a full rank square matrix. Query and sigma may have additional
    leading axes, e.g. one per storage method or noise level.
    """
    if (factor.left.shape[-2] != factor.right.shape[-1] or not factor.keep.all()
            or factor.singular.shape[-1] != factor.left.shape[-2]):
        raise ValueError('need a full rank square state')
    s = factor.singular
    scale = np.asarray(sigma, float)
    if not ((scale > 0.) & np.isfinite(scale)).all():
        raise ValueError('need a positive finite noise scale')
    x = np.asarray(query, float)
    if x.ndim < 1 or x.shape[-1] != s.shape[-1] or not np.isfinite(x).all():
        raise ValueError('need matching finite coefficients')
    near, step = alternatives(x)
    # For an error e, U^T (e + step_i e_i) = U^T e + step_i row_i(U).
    base = read(factor.left, near-x)[..., None, :]
    changes = step[..., None]*factor.left
    projected = np.concatenate([base, base+changes], -2)
    error2 = projected**2
    lam = s*s+scale[..., None]**2
    decode = np.sum(error2*(lam/s)[..., None, :]**2, -1)
    risk = np.sum(error2*lam[..., None, :], -1)
    return Costs(near, step, decode, risk)


class AwareQuery(NamedTuple):
    """The actual read consumes only a binary16 coefficient and the observation."""

    state: np.ndarray
    sigma: float
    rule: str = 'both'
    query: np.ndarray | None = None

    def write(self, key, value, *, alpha, beta, mark=False):
        k, v = np.asarray(key, float), np.asarray(value, float)
        old = np.asarray(self.state, float)
        if (old.ndim != 3 or old.shape[-1] != old.shape[-2] or k.shape != old.shape[:2]
                or v.shape != k.shape or not np.isfinite(old).all()
                or not (np.abs(np.sum(k*k, -1)-1.) < 1.e-12).all()
                or not (np.abs(np.sum(v*v, -1)-1.) < 1.e-12).all()):
            raise ValueError('expected square states and unit keys and values')
        if (not np.isscalar(self.sigma) or not np.isfinite(self.sigma) or self.sigma <= 0.
                or self.rule not in ('decode', 'read', 'both')
                or not 0. <= alpha <= 1. or not 0. <= beta <= 1.):
            raise ValueError('invalid controls')
        if mark and (self.query is not None or beta != 1.):
            raise ValueError('one mark at full writing rate required')
        state = store(write_with_prediction(old, k, v, alpha=alpha, beta=beta)[0], True)
        if mark:
            target = bound(read(state.astype(float), k)).output
        elif self.query is None:
            return self._replace(state=state)
        else:
            target = restore(decompose(old), self.query.astype(float), self.sigma)
        factor = decompose(state.astype(float))
        x = prepare(factor, target, self.sigma)
        scores = costs(factor, x, self.sigma)
        return self._replace(state=state, query=scores.choose(scores.index(self.rule)))

    def read(self, observed):
        y = np.asarray(observed, float)
        if self.query is None or y.shape != self.state.shape or not np.isfinite(y).all():
            raise ValueError('need a mark and a matching observation')
        return bound(read(y, self.query.astype(float))).output
