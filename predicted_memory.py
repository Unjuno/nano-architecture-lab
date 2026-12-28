"""Stream a single marked value using the pre-write predictions from experiment 204."""
from typing import NamedTuple

import numpy as np

from lab import write_with_prediction
from single_trace import SingleTrace, prediction_cosine
from trace_read import controls, read, reorient


class Recall(NamedTuple):
    ordinary: np.ndarray
    output: np.ndarray
    direction_norm: np.ndarray
    fallback: np.ndarray


class PredictedMemory:
    """A batched Gated DeltaNet state, a marked key and a one-vector trace.

    Supply unit keys and values in chronological order. All sequences in the
    batch mark the same time. No past value, generator settings or targets are saved.
    """
    def __init__(self, batch, key_dim, value_dim):
        if min(batch, key_dim, value_dim) < 1:
            raise ValueError('expected positive dimensions')
        self.state = np.zeros((batch, key_dim, value_dim))
        self.trace = SingleTrace(batch, key_dim)
        self.key = None

    def write(self, key, value, *, alpha, beta, mark=False):
        """Commit one write and return the adjacent-cosine proxy for diagnostics."""
        if self.key is not None and mark:
            raise ValueError('only one mark is supported')
        k, a, b = controls(key, alpha, beta)
        v = np.asarray(value, dtype=float)
        batch, dim, width = self.state.shape
        if k.shape != (batch, dim) or v.shape != (batch, width):
            raise ValueError('key or value does not match the memory')
        for data in (k, v):
            if not np.all(np.abs(np.linalg.norm(data, axis=1)-1.) <= 1e-6):
                raise ValueError('expected finite unit keys and values')
        updated, prediction = write_with_prediction(self.state, k, v, alpha=a[..., None],
                                                    beta=b[..., None])
        estimated = prediction_cosine(v, prediction)
        self.trace.push(k, alpha=a[:, 0], beta=b[:, 0], corr=estimated, mark=mark)
        if mark:
            self.key = k.copy()
        self.state = updated
        return estimated

    def recall(self, *, noise=None, gate=1.):
        """Read without mutating the memory. Noise is an optional additive matrix.

        The ordinary output is always ungated. The output gate applies only to the
        reoriented read. Exact-zero proposals fall back to the ordinary direction.
        A tiny but nonzero direction is still normalized, as in experiment 204.
        """
        if self.key is None:
            raise ValueError('no marked write')
        g = np.broadcast_to(gate, (len(self.state),))
        if not np.all((g >= 0.) & (g <= 1.)):
            raise ValueError('gate must lie in [0, 1]')
        observed = self.state
        if noise is not None:
            perturbation = np.asarray(noise, dtype=float)
            if perturbation.shape != observed.shape or not np.isfinite(perturbation).all():
                raise ValueError('noise must be finite and match the state')
            observed = observed+perturbation
        raw = read(observed, self.key)
        direction = self.trace.direction
        output, fallback = reorient(observed, direction, raw)
        return Recall(raw, g[:, None]*output, np.linalg.norm(direction, axis=1), fallback)
