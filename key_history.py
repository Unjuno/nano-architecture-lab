"""A running second moment for a protected delta write. No old values are stored."""
from typing import NamedTuple

import numpy as np

from guarded_write import step


class KeyHistory(NamedTuple):
    """The unnormalized sum of outer products, excluding the marked key."""

    outer_sum: np.ndarray
    count: int

    @classmethod
    def collect(cls, keys):
        keys = np.asarray(keys, dtype=float)
        if (keys.ndim != 3 or keys.shape[-1] < 2 or not keys.shape[1] or
                not (abs(np.sum(keys*keys, axis=2)-1.) <= 1.e-12).all()):
            raise ValueError('a nonempty sequence of unit keys per batch element is required')
        return cls(keys.swapaxes(1, 2) @ keys, keys.shape[1])

    def cost(self):
        """Blend the current empirical moment with 1/4 uniform mass."""
        d = self.outer_sum.shape[-1]
        return .75*self.outer_sum/self.count+(.25/d)*np.eye(d)

    def append(self, key):
        key = np.asarray(key, dtype=float)
        if (key.shape != self.outer_sum.shape[:2] or
                not (abs(np.sum(key*key, axis=1)-1.) <= 1.e-12).all()):
            raise ValueError('expected one unit key for each history')
        return KeyHistory(self.outer_sum+key[..., None]*key[:, None], self.count+1)

    def write(self, state, key, value, anchor, *, alpha=1.):
        """Use the history *before* observing the new key in the cost."""
        result = step(state, key, value, anchor, alpha=alpha, cost=self.cost())
        return result, self.append(key)
