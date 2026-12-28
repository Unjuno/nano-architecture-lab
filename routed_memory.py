"""Streaming single-mark readout J from experiment 213."""
import numpy as np

from predicted_memory import PredictedMemory, Recall
from route_trace import decisions
from trace_read import controls, dot, propagate, read, reorient


class RoutedMemory:
    """Choose a direction once and handle an immediate full overwrite separately.

    Use one marked write at beta=1 across the batch. Supply chronological unit
    keys and values. Call step with query=True at any write after the mark. No
    query is required to trigger the first post-mark choice.
    """
    def __init__(self, batch, key_dim, value_dim):
        self._memory = PredictedMemory(batch, key_dim, value_dim)
        self._pending = False

    @property
    def state(self):
        return self._memory.state

    def step(self, key, value, *, alpha, beta, mark=False, query=False, noise=None):
        """Write, then optionally return a Recall for this time only.

        Noise is added to the read, never to the next write. To avoid storing a
        second direction, the immediate special read must be requested at the
        corresponding step. An exact zero proposal uses the ordinary read.
        """
        memory = self._memory
        if query and (memory.key is None or mark):
            raise ValueError('query only at writes after the marked one')
        if mark and not np.all(np.asarray(beta) == 1.):
            raise ValueError('the marked write requires beta=1')
        if noise is not None:
            noise = np.asarray(noise, dtype=float)
            if not query or noise.shape != self.state.shape or not np.isfinite(noise).all():
                raise ValueError('noise requires a query and a finite matrix matching the state')

        first = self._pending
        proxy = memory.write(key, value, alpha=alpha, beta=beta, mark=mark)
        self._pending = mark
        direction = memory.trace.direction
        if first:
            k, a, b = controls(key, alpha, beta)
            _, use_prediction = decisions(dot(memory.key, k), proxy)
            f = propagate(memory.key, k, a, b)
            # This reset after the write equals resetting to (marked key, 0)
            # before it. Rows that chose prediction keep their updated trace.
            direction[~use_prediction] = f[~use_prediction]
            memory.trace.product[~use_prediction] = 0.
            if query:
                # Override this read only. Do not replace the persistent trace.
                direction = np.where(b == 1., f, direction)
        if not query:
            return None
        observed = self.state if noise is None else self.state+noise
        raw = read(observed, memory.key)
        output, fallback = reorient(observed, direction, raw)
        return Recall(raw, output, np.linalg.norm(direction, axis=1), fallback)
