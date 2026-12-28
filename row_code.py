"""Keep a single marked vector in the moving coordinates of the current state."""
from typing import NamedTuple

import numpy as np

from lab import write_with_prediction
from trace_read import read


class Decomposition(NamedTuple):
    left: np.ndarray
    singular: np.ndarray
    right: np.ndarray
    keep: np.ndarray

    def decode(self, code):
        """Minimum-norm solution of S h = q, using a relative rank cutoff."""
        weights = read(self.left, code)
        weights = np.divide(weights, self.singular, where=self.keep, out=np.zeros_like(weights))
        return read(self.right, weights)

    def project(self, value):
        weights = np.einsum('...ij,...j->...i', self.right, value)
        return read(self.right, self.keep*weights)


def decompose(state):
    u, s, vt = np.linalg.svd(state, full_matrices=False)
    return Decomposition(u, s, vt, s > 1.e-12*s[..., :1])


def encode(state, value):
    return np.einsum('...ij,...j->...i', state, value)


class RowCode(NamedTuple):
    """Only the main matrix and, once marked, a key-dimensional code persist."""
    state: np.ndarray
    code: np.ndarray | None = None

    def write(self, key, value, *, alpha, beta, mark=False):
        """For a single shared mark and scalar rates, return new memory and diagnostics.

        The pre-write prediction and the temporary decode are returned for external
        controls in the experiment. They are never passed into the following write.
        """
        if mark and (beta != 1. or self.code is not None):
            raise ValueError('a single mark at beta=1 is required')
        if self.code is None:
            decoded = rank = None
        else:
            before = decompose(self.state)
            decoded = before.decode(self.code)
            rank = before.keep.sum(-1)
        state, forecast = write_with_prediction(self.state, key, value, alpha=alpha, beta=beta)
        if mark:
            code = encode(state, read(state, key))
        elif decoded is not None:
            code = encode(state, decoded)
        else:
            code = None
        return RowCode(state, code), forecast, decoded, rank

    def decode(self, noise=None):
        if self.code is None:
            raise ValueError('no marked write')
        observed = self.state if noise is None else self.state+noise
        return decompose(observed).decode(self.code)
