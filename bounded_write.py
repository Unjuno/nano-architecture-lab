"""Constrain the operator on the plane orthogonal to a protected read."""
from typing import NamedTuple

import numpy as np

from guarded_write import GuardedStep, _normal_component, _vectors, metric, optimal


class Limited(NamedTuple):
    direction: np.ndarray
    transverse: np.ndarray
    limit: np.ndarray


def limit_turn(key, anchor, z, *, alpha, rho):
    """Keep k'z fixed, minimizing ||new_z-z|| at a specified operator-norm cap.

    z must be orthogonal to anchor, with 0 <= k'z <= 1.  rho=alpha
    removes all motion transverse to the projected key.  At exact
    collinearity the direction is unchanged, since k vanishes on the plane.
    """
    key, anchor = _vectors(key, anchor)
    z = np.asarray(z, float)
    if (z.shape != key.shape or not np.isfinite(z).all() or
            not (abs(np.sum(z*anchor, axis=1)) <= 1.e-12).all()):
        raise ValueError('expected a finite orthogonal write direction')
    if not 0. < alpha <= rho <= 1.:
        raise ValueError('expected 0 < alpha <= rho <= 1')
    p = _normal_component(_normal_component(key, anchor), anchor)
    t = np.linalg.norm(p, axis=1)
    along = np.divide(p, t[:, None], out=np.zeros_like(p), where=t[:, None] > 0.)
    length = np.sum(along*z, axis=1)
    c = t*length
    if not ((c >= -1.e-12) & (c <= 1.+1.e-12)).all():
        raise ValueError('expected a current-write response in [0,1]')
    # Evaluate the squared cap without subtracting two nearly equal squares.
    b = rho/alpha
    gap = (b-1.)*(b+1.)
    limit = np.sqrt(np.maximum(0., gap*(1.-((1.-c)/b)**2)))
    transverse = z-length[:, None]*along
    delta = t*np.linalg.norm(transverse, axis=1)
    remove = np.divide(np.maximum(0., delta-limit), delta,
                       out=np.zeros_like(delta), where=delta > 0.)
    return Limited(z-remove[:, None]*transverse, delta, limit)


def step(state, key, value, anchor, *, alpha=.995, rho=.9975):
    """Protected update from the current state moment, with a bound on state growth."""
    y = np.asarray(state, float)
    v = np.asarray(value, float)
    key, anchor = _vectors(key, anchor)
    if (y.ndim != 3 or y.shape[:2] != key.shape or v.shape != y.shape[::2]
            or not np.isfinite(y).all() or not np.isfinite(v).all()):
        raise ValueError('expected finite compatible states, keys and values')
    direction = optimal(key, anchor, metric(y))
    z = limit_turn(key, anchor, direction, alpha=alpha, rho=rho).direction
    prior = alpha*y
    prediction = (key[:, None] @ prior)[:, 0]
    return GuardedStep(prior+z[:, :, None]*(v-prediction)[:, None], prediction, z)
