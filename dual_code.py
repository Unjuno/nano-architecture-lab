"""Use the clean write state to store a regularized query instead of the raw row code."""
from typing import NamedTuple

import numpy as np

from empirical_read import bound, solve
from lab import write_with_prediction
from row_code import decompose, encode
from trace_read import read


def coordinates(state, code, sigma):
    """Map the key-dimensional code q to the query (S S' + sigma^2 I)^-1 q."""
    s = np.asarray(sigma, float)
    if not ((s > 0.) & np.isfinite(s)).all():
        raise ValueError('expected a positive finite noise level')
    return solve(state @ state.swapaxes(-2, -1), s*s, code)


def recover(state, query, sigma):
    """Undo the coordinate change before the next write. Uses a clean state."""
    return encode(state, read(state, query))+np.asarray(sigma)[..., None]**2*query


def recall(observed, query):
    """Only the observed matrix and the stored coefficients are needed for a read."""
    return bound(read(observed, query))


class DualRowCode(NamedTuple):
    """Scalar rates, one shared mark, and a known positive observation-noise level.

    The stored query is a key-dimensional vector. The clean state is accessible
    at every write. Observation noise must be confined to reads.
    """
    state: np.ndarray
    sigma: float
    query: np.ndarray | None = None

    def write(self, key, value, *, alpha, beta, mark=False):
        if not np.isfinite(self.sigma) or self.sigma <= 0.:
            raise ValueError('expected a positive finite noise level')
        if mark and (beta != 1. or self.query is not None):
            raise ValueError('a single mark at beta=1 is required')
        state = write_with_prediction(self.state, key, value, alpha=alpha, beta=beta)[0]
        if mark:
            target = read(state, key)
        elif self.query is not None:
            code = recover(self.state, self.query, self.sigma)
            target = decompose(self.state).decode(code)
        else:
            return self._replace(state=state)
        return self._replace(state=state, query=coordinates(state, encode(state, target), self.sigma))

    def read(self, observed):
        if self.query is None:
            raise ValueError('no marked write')
        if observed.shape != self.state.shape or not np.isfinite(observed).all():
            raise ValueError('expected one finite observed matrix per stored query')
        return recall(observed, self.query)
