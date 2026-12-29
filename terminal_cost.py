"""The expected output error of a protected write, including changes to old errors."""
from typing import NamedTuple

import numpy as np

from query_moments import Archive, outer, times
from trace_read import dot


def quadratic(x, matrix):
    return dot(x, times(matrix, x))


def weighted_history(earlier, later, copies=6):
    if type(copies) is not int or copies < 1 or min(earlier.count, later.count) < 0:
        raise ValueError('positive integer repetition count and nonnegative history sizes required')
    return Archive(*(copies*x+y for x, y in zip(earlier, later, strict=True)))


class TerminalCost(NamedTuple):
    """All arrays are conditioned on keys. Constant pre-existing error is omitted."""
    key: np.ndarray
    anchor: np.ndarray
    gram: np.ndarray
    energy: np.ndarray
    cross: np.ndarray

    @classmethod
    def from_history(cls, state, archive, key, anchor, *, alpha, corr):
        if (archive.count <= 0 or not 0. < alpha <= 1.
                or not (np.abs(corr) <= 1.).all()
                or not (abs(dot(key, key)-1.) <= 1.e-12).all()
                or not (abs(dot(anchor, anchor)-1.) <= 1.e-12).all()):
            raise ValueError('need a nonempty archive, valid rate, correlation and unit keys')
        d = archive.gram/archive.count
        predicted = times(state.gram, key)
        recent = corr*state.recent
        g = 1.+alpha*dot(key, alpha*predicted-2.*recent)
        if not (g > 0.).all():
            raise ValueError('residual energy must be positive')
        # E[S e] and E[U e] where U is the weighted mean of k_i v_i^T.
        left = recent-alpha*predicted
        right = (corr*archive.recent-alpha*times(archive.cross.swapaxes(-2, -1), key))/archive.count
        return cls(key, anchor, d, g, alpha*times(d, left)-right)

    def error(self, z):
        return (self.energy*((1.-dot(self.key, z))**2+quadratic(z, self.gram))
                +2.*dot(z, self.cross))

    def direction(self):
        """Minimum for the current query distribution. Requires full rank on the tangent space."""
        m = self.anchor
        fixed = outer(m, m)
        free = np.eye(m.shape[-1])-fixed
        h = self.gram+outer(self.key, self.key)
        matrix = free @ h @ free + fixed
        target = self.key-self.cross/self.energy[..., None]
        return np.linalg.solve(matrix, times(free, target)[..., None])[..., 0]

    def excess(self, z, best):
        diff = z-best
        return self.energy*(dot(self.key, diff)**2+quadratic(diff, self.gram))

    def decompose(self, reference, candidate, regularized):
        """Candidate minus reference when the latter minimizes the regularized objective."""
        delta = candidate-reference
        local = self.energy*(dot(self.key, delta)**2+quadratic(delta, regularized))
        change = self.gram-regularized
        tilt = self.energy*dot(delta, times(change, candidate+reference))
        return local, tilt, 2.*dot(self.cross, delta)
