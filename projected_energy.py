"""Read with projected direction and amplitude, retaining the marked key for one step."""
import numpy as np

from energy_read import compact_read
from predicted_memory import CompactMemory
from route_trace import decisions
from routed_memory import orthogonal
from trace_read import controls, dot, propagate


class ProjectedEnergyMemory:
    """Experiment 226. Only the first post-mark decision needs the marked key.

    Use unit keys and values and mark exactly one write, with beta=1.
    Strong writes (beta >= 0.75) use a transient projection for the read.
    Calls with query=False still update the state, trace and route choice.
    """
    def __init__(self, batch, key_dim, value_dim):
        self._memory = CompactMemory(batch, key_dim, value_dim)
        self._pending_key = None

    @property
    def state(self):
        return self._memory.state

    def step(self, key, value, *, alpha, beta, mark=False, query=False, noise=None):
        """Write, select once, then optionally return a CompactRecall at this time."""
        memory = self._memory
        if query and (mark or memory.trace.direction is None):
            raise ValueError('query only after the marked write')
        if mark and not (np.asarray(beta) == 1.).all():
            raise ValueError('the marked write requires beta=1')
        if noise is not None:
            noise = np.asarray(noise, dtype=float)
            if not query or noise.shape != memory.state.shape or not np.isfinite(noise).all():
                raise ValueError('noise requires a query and a finite matrix matching the state')
        proxy = memory.write(key, value, alpha=alpha, beta=beta, mark=mark)
        direction = memory.trace.direction
        if mark:
            self._pending_key = np.array(key, dtype=float, copy=True)
        elif self._pending_key is not None:
            k, a, b = controls(key, alpha, beta)
            _, use = decisions(dot(self._pending_key, k), proxy)
            direction[~use] = propagate(self._pending_key, k, a, b)[~use]
            memory.trace.product[~use] = 0.
            self._pending_key = None
        if not query:
            return None
        p = orthogonal(direction, np.asarray(key, dtype=float))
        selected = np.where(np.asarray(beta)[..., None] >= .75, p, direction)
        observed = self.state if noise is None else self.state+noise
        return compact_read(observed, selected)
