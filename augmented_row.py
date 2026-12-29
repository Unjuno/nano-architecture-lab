"""Keep one axis outside the row space through an adjacent value cosine."""
from typing import NamedTuple

import numpy as np

from dual_code import coordinates, recall, recover
from lab import write_with_prediction
from row_code import decompose, encode
from trace_read import dot, read

CUTOFF = 1.e-10


def unit_residual(residual):
    size = np.linalg.norm(residual, axis=-1)
    reciprocal = np.divide(1., size, out=np.zeros_like(size), where=size > CUTOFF)
    return residual*reciprocal[..., None], reciprocal


def residual_axis(factor, value):
    # Re-orthogonalize before normalizing a nearly vanishing residual.
    residual = value-factor.project(value)
    return unit_residual(residual-factor.project(residual))


def axis(factor, value):
    """Return the temporary axis and the d numbers needed to use it next time."""
    v = encode(factor.right, value)
    weights = np.divide(v, factor.singular, out=np.zeros_like(v), where=factor.keep)
    delta, scale = residual_axis(factor, value)
    code = read(factor.left.swapaxes(-1, -2), weights)*scale[..., None]
    return delta, code


def residual_cosine(projected, value, reciprocal, corr=None, *, single=False):
    """Cosine between the two residuals. An unseen direction can rotate but not stretch."""
    size = dot(projected, projected)
    old_scale = np.sqrt(1.+size)
    inner = dot(projected, value)
    known = corr is not None
    if not known:
        # Estimate r from the preceding projection using the shrinkage of experiment 225.
        penalty = 2./(value.shape[-1]-1)
        corr = np.clip(inner*old_scale/(size+penalty), -1., 1.)
    if not (np.abs(corr) <= 1.).all():
        raise ValueError('invalid cosine')
    ratio = np.clip((old_scale*corr-inner)*reciprocal, -1., 1.)
    if known:
        # Nonzero residuals in one dimension have cosine +1 or -1.
        return np.where(single, np.sign(ratio), ratio)
    return ratio


def transfer(factor, state, code, probe, amount, incoming, corr=None):
    """Represent the tracked value on span(rows of the old state, incoming)."""
    current = factor.decode(code)
    unit, inverse = residual_axis(factor, incoming)
    projected = read(state, probe)
    single = incoming.shape[-1]-factor.keep.sum(-1) == 1
    rho = residual_cosine(projected, incoming, inverse, corr, single=single)
    return current+(amount*rho)[..., None]*unit


class AugmentedRow(NamedTuple):
    """Clean main matrix plus a ridge read query, normalized probe and one signed amount.

    sigma is a fixed control, independent of the data. The last value is not kept.
    Passing corr=None uses a projection estimate. Supplied correlations refer to
    the preceding and incoming values, not to the keys.
    """
    state: np.ndarray
    sigma: float
    query: np.ndarray | None = None
    probe: np.ndarray | None = None
    amount: np.ndarray | None = None

    def write(self, key, value, *, alpha, beta, mark=False, corr=None):
        s = self.state
        k, v = np.asarray(key, float), np.asarray(value, float)
        if (s.ndim != 3 or min(s.shape) < 1 or s.shape[-1] < 2 or k.shape != s.shape[:2]
                or v.shape != s.shape[::2] or not np.isfinite(s).all()
                or not (np.abs(dot(k, k)-1.) < 1.e-12).all()
                or not (np.abs(dot(v, v)-1.) < 1.e-12).all()):
            raise ValueError('expected a finite state and matching unit keys and values')
        if (np.ndim(self.sigma) != 0 or not np.isfinite(self.sigma) or self.sigma <= 0.
                or np.ndim(alpha) != 0 or np.ndim(beta) != 0
                or not 0. <= alpha <= 1. or not 0. <= beta <= 1.):
            raise ValueError('expected scalar gates and a positive noise scale')
        if mark and (beta != 1. or self.query is not None):
            raise ValueError('a single mark at beta=1 is required')
        state = write_with_prediction(s, k, v, alpha=alpha, beta=beta)[0]
        if mark:
            query = coordinates(state, encode(state, v), self.sigma)
            return AugmentedRow(state, self.sigma, query, np.zeros_like(k), np.zeros(len(k)))
        if self.query is None:
            return self._replace(state=state)
        if corr is not None:
            corr = np.broadcast_to(np.asarray(corr, float), (len(v),))
        q = recover(s, self.query, self.sigma)
        temporary = transfer(decompose(s), s, q, self.probe, self.amount, v, corr)
        query = coordinates(state, encode(state, temporary), self.sigma)
        unit, probe = axis(decompose(state), v)
        return AugmentedRow(state, self.sigma, query, probe, dot(temporary, unit))

    def read(self, observed):
        if self.query is None:
            raise ValueError('no marked value')
        if np.shape(observed) != self.state.shape or not np.isfinite(observed).all():
            raise ValueError('bad observation')
        return recall(observed, self.query).output
