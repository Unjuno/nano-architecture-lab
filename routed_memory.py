"""Streaming single-mark readouts from experiments 213 and 224."""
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

    def _read_direction(self, direction, key, beta, first_write):
        if first_write is None:
            return direction
        return np.where(np.asarray(beta)[..., None] == 1., first_write, direction)

    def step(self, key, value, *, alpha, beta, mark=False, query=False, noise=None):
        """Write, then optionally return a Recall for this time only.

        Noise is added to the read, never to the next write. To avoid storing a
        second direction, a gate-dependent read must be requested at the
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
        f = None
        if first:
            k, a, b = controls(key, alpha, beta)
            _, use_prediction = decisions(dot(memory.key, k), proxy)
            f = propagate(memory.key, k, a, b)
            # This reset after the write equals resetting to (marked key, 0)
            # before it. Rows that chose prediction keep their updated trace.
            direction[~use_prediction] = f[~use_prediction]
            memory.trace.product[~use_prediction] = 0.
        if not query:
            return None
        # Override this read only. Do not replace the persistent trace.
        direction = self._read_direction(direction, key, beta, f)
        observed = self.state if noise is None else self.state+noise
        raw = read(observed, memory.key)
        output, fallback = reorient(observed, direction, raw)
        return Recall(raw, output, np.linalg.norm(direction, axis=1), fallback)


def orthogonal(direction, key):
    """Project onto the orthogonal complement of the incoming unit key."""
    return direction-key*dot(direction, key)[:, None]


class ProjectedMemory(RoutedMemory):
    """Experiment 224, C. Project only the current output at beta >= 0.75.

    Keep the original post-write trace for the next step. This uses the same
    state as RoutedMemory and has no separate schedule or lag counter.
    """
    def _read_direction(self, direction, key, beta, first_write):
        projected = orthogonal(direction, np.asarray(key, dtype=float))
        return np.where(np.asarray(beta)[..., None] >= .75, projected, direction)
