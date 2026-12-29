"""Start a usable single-mark trace with S_mark v_mark rather than estimated past correlations."""
from typing import NamedTuple

import numpy as np

from empirical_read import empirical_read
from energy_read import compact_read
from lab import write_with_prediction
from previous_probe import estimate, probes
from trace_read import controls, propagate


def initialize(state, value):
    """Take the inner product of each clean state row with the value being marked."""
    return np.einsum('...dp,...p->...d', state, value)


class ProductTrace(NamedTuple):
    """After marking, retain two key-width arrays and one scalar in addition to S."""

    state: np.ndarray
    direction: np.ndarray | None = None
    product: np.ndarray | None = None
    code: np.ndarray | None = None

    def write(self, key, value, *, alpha, beta, mark=False, refine=True):
        """Use the probe saved at the preceding step, then prepare one for the next step."""
        k, a, b = controls(key, alpha, beta)
        value = np.asarray(value, float)
        if (self.state.ndim != 3 or self.state.shape[:2] != k.shape
                or self.state.shape[2] < 2 or self.state.shape[::2] != value.shape
                or not np.isfinite(value).all() or not np.isfinite(self.state).all()):
            raise ValueError('expected finite matching batches')
        for x in (k, value):
            if not (abs(np.sum(x*x, axis=-1)-1.) < 1.e-12).all():
                raise ValueError('unit keys and values required')
        if mark and (self.direction is not None or not (b == 1.).all()):
            raise ValueError('use exactly one full marked write')
        state, _ = write_with_prediction(self.state, k, value, alpha=a[..., None], beta=b[..., None])
        if mark:
            direction = initialize(state, value)
            product = np.ones_like(b)
        elif self.direction is not None:
            product = self.product*estimate(self.state, self.code, value)[:, None]
            direction = propagate(self.direction, k, a, b)+b*product*k
        else:
            return ProductTrace(state)
        first, second = probes(state, k, value, refine=refine)
        return ProductTrace(state, direction, product, (second if refine else first).code)

    def read(self, *, mode='Z', noise=None):
        if self.direction is None:
            raise ValueError('no marked value')
        observed = self.state if noise is None else self.state+np.asarray(noise, float)
        if observed.shape != self.state.shape or not np.isfinite(observed).all():
            raise ValueError('invalid read noise')
        if mode == 'E':
            return compact_read(observed, self.direction).output
        if mode == 'Z':
            return empirical_read(observed, self.direction).output
        raise ValueError('expected E or Z')
