"""Exact quadratic errors averaged over values, conditional on the key sequence."""
from typing import NamedTuple

import numpy as np


def outer(x, y):
    return x[..., :, None]*y[..., None, :]


def times(a, x):
    return (a @ x[..., None])[..., 0]


class Archive(NamedTuple):
    """Scoring only. No archive state influences a write.

    For past rows U = sum k_i v_i^T retain sum k_i k_i^T, E[S U^T],
    E[U v_current] and the number of queries.
    """

    gram: np.ndarray
    cross: np.ndarray
    recent: np.ndarray
    count: int

    @classmethod
    def empty(cls, *shape):
        matrix = np.zeros((*shape, shape[-1]))
        return cls(matrix, matrix, np.zeros(shape), 0)

    def advance(self, key, z, *, alpha, corr):
        """Update cross moments after a write but do not score its own key as past."""
        recent = self.recent*corr
        delta = recent-alpha*times(self.cross.swapaxes(-2, -1), key)
        return Archive(self.gram, alpha*self.cross+outer(z, delta), recent, self.count)

    def append(self, key, current):
        return Archive(self.gram+outer(key, key), self.cross+outer(current, key),
                       self.recent+key, self.count+1)

    def score(self, moment):
        if not self.count:
            raise ValueError('empty query archive')
        square = np.sum(moment*self.gram, axis=(-1, -2))
        linear = np.trace(self.cross, axis1=-2, axis2=-1)
        return 1.+(square-2.*linear)/self.count


class StateMoments(NamedTuple):
    """E[S S^T] and E[S v_current]. Gates and write directions are fixed given keys."""

    gram: np.ndarray
    recent: np.ndarray

    @classmethod
    def empty(cls, *shape):
        return cls(np.zeros((*shape, shape[-1])), np.zeros(shape))

    def advance(self, key, z, *, alpha, corr):
        """Batch controls use a trailing singleton axis, or a scalar for all rows."""
        scale = np.expand_dims(alpha*alpha, -1) if np.ndim(alpha) else alpha*alpha
        prior = scale*self.gram
        v = (alpha*corr)*self.recent
        u = times(prior, key)
        delta = v-u
        pre = 1.+np.sum(key*(u-2.*v), -1)
        second = prior+outer(z, delta)+outer(delta, z)+outer(z, z)*pre[..., None, None]
        current = v+z*(1.-np.sum(key*v, -1, keepdims=True))
        return StateMoments(second, current)

    def score(self, key):
        return 1.+np.sum(key*(times(self.gram, key)-2.*self.recent), -1)
