"""One marked read protected by restricting only the update side of a delta write."""
from typing import NamedTuple

import numpy as np


class GuardedStep(NamedTuple):
    state: np.ndarray
    prediction: np.ndarray
    direction: np.ndarray


def _vectors(key, anchor):
    key = np.asarray(key, dtype=float)
    anchor = np.asarray(anchor, dtype=float)
    if key.ndim != 2 or anchor.shape != key.shape or key.shape[1] < 2:
        raise ValueError('expected matching batches of unit vectors')
    for vec in (key, anchor):
        if not (np.abs(np.sum(vec*vec, axis=-1)-1.) <= 1.e-12).all():
            raise ValueError('expected unit vectors')
    return key, anchor


def _normal_component(vec, anchor):
    parallel = np.sum(vec*anchor, axis=-1, keepdims=True)
    return vec-anchor*parallel


def capped(key, anchor, limit=1.):
    """Closest to a full write under ||delta|| <= limit * ||innovation||.

    limit=None instead imposes an exact full write and rejects collisions.
    """
    key, anchor = _vectors(key, anchor)
    p = _normal_component(_normal_component(key, anchor), anchor)
    t = np.linalg.norm(p, axis=-1, keepdims=True)
    active = t > 1.e-12
    gain = np.divide(1., t, out=np.zeros_like(t), where=active)
    if limit is None:
        if not active.all():
            raise ValueError('no exact protected direction for a collinear key')
        return p*gain**2
    if not np.isfinite(limit) or limit < 0.:
        raise ValueError('expected a nonnegative finite limit or None')
    return (p*gain)*np.minimum(limit, gain)


def metric(vectors, *, shrink=.25):
    """Second moment of columns with trace scaled to one, mixed with I/d."""
    x = np.asarray(vectors, float)
    if x.ndim != 3 or not (0. <= shrink <= 1.) or not np.isfinite(x).all():
        raise ValueError('expected a batch of matrices and shrinkage in [0,1]')
    size = x.shape[1]
    gram = x @ x.swapaxes(1, 2)
    mass = np.trace(gram, axis1=1, axis2=2)[:, None, None]
    uniform = np.eye(size)/size
    scaled = np.divide(gram, mass, out=np.broadcast_to(uniform, gram.shape).copy(), where=mass > 0.)
    return (1.-shrink)*scaled+shrink*uniform


def optimal(key, anchor, cost=None):
    """Minimize current error plus the change on probes with second moment cost.

    cost=None selects the uniform sphere. An explicit cost is symmetric
    positive definite with shape (batch, key dimension, key dimension).
    """
    key, anchor = _vectors(key, anchor)
    n, d = key.shape
    p = _normal_component(key, anchor)
    if cost is None:
        return p/(1./d+np.sum(p*p, axis=-1, keepdims=True))
    cost = np.asarray(cost, float)
    if (cost.shape != (n, d, d) or not np.isfinite(cost).all() or
            not (np.abs(cost-cost.swapaxes(1, 2)) < 1.e-12).all()):
        raise ValueError('expected symmetric finite second moments')
    if not (np.linalg.eigvalsh(cost)[:, 0] > 0.).all():
        raise ValueError('cost must be positive definite')
    along = anchor[..., None]*anchor[:, None, :]
    plane = np.eye(d)-along
    x = np.linalg.solve(plane @ cost @ plane+along, p[..., None])[..., 0]
    x = _normal_component(x, anchor)
    return x/(1.+np.sum(x*p, axis=-1, keepdims=True))


def step(state, key, value, anchor, *, alpha=1., cost=None):
    """Keep the decay of the marked read but add none of the new write to it."""
    direction = optimal(key, anchor, cost)
    y = np.asarray(state, float)
    v = np.asarray(value, float)
    if y.ndim != 3 or y.shape[:2] != direction.shape or v.shape != y.shape[::2]:
        raise ValueError('incompatible state, keys and values')
    if not (np.isfinite(y).all() and np.isfinite(v).all() and 0. < alpha <= 1.):
        raise ValueError('expected finite data and a retention rate in (0,1]')
    prior = alpha*y
    prediction = (np.asarray(key, float)[:, None] @ prior)[:, 0]
    return GuardedStep(prior+direction[..., None]*(v-prediction)[:, None], prediction, direction)
