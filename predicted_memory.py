"""Stream a single marked value using the pre-write predictions from experiments 204 and 207."""
from typing import NamedTuple

import numpy as np

from energy_read import compact_read
from lab import write_with_prediction
from single_trace import SingleTrace, prediction_cosine
from trace_read import controls, read, reorient


class Recall(NamedTuple):
    ordinary: np.ndarray
    output: np.ndarray
    direction_norm: np.ndarray
    fallback: np.ndarray


class _TraceMemory:
    """One marked write per batch with no supplied transition similarities."""
    def __init__(self, batch, key_dim, value_dim):
        if min(batch, key_dim, value_dim) < 1:
            raise ValueError('expected positive dimensions')
        self.state = np.zeros((batch, key_dim, value_dim))
        self.trace = SingleTrace(batch, key_dim)

    def _advance(self, key, value, alpha, beta, mark):
        if mark and self.trace.direction is not None:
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
        self.state = updated
        return k, estimated

    def _observed(self, noise):
        if self.trace.direction is None:
            raise ValueError('no marked write')
        observed = self.state
        if noise is not None:
            perturbation = np.asarray(noise, dtype=float)
            if perturbation.shape != observed.shape or not np.isfinite(perturbation).all():
                raise ValueError('noise must be finite and match the state')
            observed = observed+perturbation
        return observed


class CompactMemory(_TraceMemory):
    """Experiment 207, E_R. Keep just the main state, a vector and one product.

    Mark a single time for the entire batch. Keys and values must have unit norm.
    No separate copy of the marked key or target is kept.
    """
    def write(self, key, value, *, alpha, beta, mark=False):
        """Commit a write and return its pre-write cosine proxy."""
        _, estimated = self._advance(key, value, alpha, beta, mark)
        return estimated

    def recall(self, *, noise=None):
        """Read at most unit length. A zero trace or a zero projection returns zero."""
        return compact_read(self._observed(noise), self.trace.direction)


class PredictedMemory(_TraceMemory):
    """A batched Gated DeltaNet state, a marked key and a one-vector trace.

    Supply unit keys and values in chronological order. All sequences in the
    batch mark the same time. No past value, generator settings or targets are saved.
    """
    def __init__(self, batch, key_dim, value_dim):
        super().__init__(batch, key_dim, value_dim)
        self.key = None

    def write(self, key, value, *, alpha, beta, mark=False):
        """Commit one write and return the adjacent-cosine proxy for diagnostics."""
        k, estimated = self._advance(key, value, alpha, beta, mark)
        if mark:
            self.key = k.copy()
        return estimated

    def recall(self, *, noise=None, gate=1.):
        """Read without mutating the memory. Noise is an optional additive matrix.

        The ordinary output is always ungated. The output gate applies only to the
        reoriented read. Exact-zero proposals fall back to the ordinary direction.
        A tiny but nonzero direction is still normalized, as in experiment 204.
        """
        g = np.broadcast_to(gate, (len(self.state),))
        if not np.all((g >= 0.) & (g <= 1.)):
            raise ValueError('gate must lie in [0, 1]')
        observed = self._observed(noise)
        raw = read(observed, self.key)
        direction = self.trace.direction
        output, fallback = reorient(observed, direction, raw)
        return Recall(raw, g[:, None]*output, np.linalg.norm(direction, axis=1), fallback)
